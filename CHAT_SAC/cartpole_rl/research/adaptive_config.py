"""Typed, immutable configuration for reset-only adaptive randomization.

Only one existing episode-randomizable simulator parameter is adapted at a
time. The controller is independent of that parameter's name; the existing
simulator schema owns physical ranges and integer/float types.

Optional ``phases`` run in order. A phase either adapts one listed parameter
until its target range qualifies, or (without a parameter) holds the current
condition until the evaluation passes. A phase may replace the training
reward. Every parameter is randomized from the start at its initial range.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
import hashlib
import json
import math
from numbers import Integral, Real

from ..physics import SimulatorConfig
from .domain_randomization import CONTINUOUS_DELAY, RANDOMIZABLE_PARAMETERS, validate_randomization


class _FrozenMapping(Mapping):
    __slots__ = ("_data",)

    def __init__(self, values):
        object.__setattr__(self, "_data", dict(values))

    def __getitem__(self, name):
        return self._data[name]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def __setattr__(self, *_):
        raise TypeError("Adaptive configuration mappings are immutable")

    def __deepcopy__(self, memo):
        return self


def _mapping(value, name):
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a mapping with text keys")
    return dict(value)


def _strict(values, cls, name):
    values = _mapping(values, name)
    unknown = set(values) - {item.name for item in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {name} fields: {sorted(unknown)}")
    return values


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite")
    try:
        value = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be finite") from error
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _fraction(value, name):
    value = _number(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be a fraction in [0, 1]")
    return value


def _boolean(value, name):
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false")
    return value


def _freeze(value, path="fixed", active=None):
    active = set() if active is None else active
    if isinstance(value, (Mapping, list, tuple)):
        if id(value) in active:
            raise ValueError(f"adaptive.{path} contains a cyclic YAML alias")
        active.add(id(value))
        try:
            if isinstance(value, Mapping):
                return _FrozenMapping({key: _freeze(item, f"{path}.{key}", active)
                                       for key, item in _mapping(value, f"adaptive.{path}").items()})
            return tuple(_freeze(item, f"{path}[{i}]", active) for i, item in enumerate(value))
        finally:
            active.remove(id(value))
    if value is None or isinstance(value, (str, bool, Integral)):
        return int(value) if isinstance(value, Integral) and not isinstance(value, bool) else value
    if isinstance(value, Real) and math.isfinite(value):
        return float(value)
    raise ValueError(f"adaptive.{path} must contain only finite YAML values")


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


_SIM_DEFAULTS = SimulatorConfig().to_dict()
_INTEGER_PARAMETERS = {name for name in RANDOMIZABLE_PARAMETERS
                       if isinstance(_SIM_DEFAULTS.get(name), int) and not isinstance(_SIM_DEFAULTS.get(name), bool)}


@dataclass(frozen=True)
class AdaptiveParameterSpec:
    name: str
    initial_range: tuple[float, float]
    allowed_range: tuple[float, float]
    increase_step: float
    decrease_step: float
    distribution: str = "uniform"
    movable_boundary: str = "upper"
    integer: bool = False

    def __post_init__(self):
        if not isinstance(self.name, str) or self.name not in RANDOMIZABLE_PARAMETERS:
            raise ValueError(f"Unknown or non-randomizable adaptive simulator parameter: {self.name!r}")
        if self.distribution != "uniform":
            raise ValueError(f"adaptive.parameters.{self.name}.distribution must be uniform")
        if self.movable_boundary not in ("upper", "both"):
            raise ValueError(f"adaptive.parameters.{self.name}.movable_boundary must be upper or both")
        _boolean(self.integer, f"adaptive.parameters.{self.name}.integer")
        continuous = self.name == CONTINUOUS_DELAY and not self.integer
        if self.integer != (self.name in _INTEGER_PARAMETERS) and not continuous:
            required = "true" if self.name in _INTEGER_PARAMETERS else "false"
            raise ValueError(f"adaptive.parameters.{self.name}.integer must be {required} for the existing simulator schema")
        cast = _integer if self.integer else _number
        for field_name in ("initial_range", "allowed_range"):
            pair = getattr(self, field_name)
            if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
                raise ValueError(f"adaptive.parameters.{self.name}.{field_name} needs two ordered bounds")
            converted = tuple(cast(value, f"adaptive.parameters.{self.name}.{field_name}") for value in pair)
            if converted[0] > converted[1]:
                raise ValueError(f"adaptive.parameters.{self.name}.{field_name} minimum exceeds maximum")
            object.__setattr__(self, field_name, converted)
        for field_name in ("increase_step", "decrease_step"):
            value = getattr(self, field_name)
            value = (_integer(value, f"adaptive.parameters.{self.name}.{field_name}", 1) if self.integer else
                     _number(value, f"adaptive.parameters.{self.name}.{field_name}", positive=True))
            object.__setattr__(self, field_name, value)
        low, high = self.initial_range
        allowed_low, allowed_high = self.allowed_range
        if not allowed_low <= low <= high <= allowed_high:
            raise ValueError(f"adaptive.parameters.{self.name}.initial_range must lie inside allowed_range")
        if self.name == "friction_scale" and allowed_low < 0:
            raise ValueError("adaptive friction_scale must be nonnegative")

    @property
    def both(self):
        """Both bounds move: expansion widens the range around its initial interval."""
        return self.movable_boundary == "both"

    @property
    def sampler_kind(self):
        return "integer" if self.integer else "uniform"

    def randomization(self, bounds=None):
        return {self.name: {self.sampler_kind: list(self.initial_range if bounds is None else bounds)}}

    def to_dict(self):
        return {"distribution": self.distribution, "initial_range": list(self.initial_range),
                "allowed_range": list(self.allowed_range), "movable_boundary": self.movable_boundary,
                "increase_step": self.increase_step, "decrease_step": self.decrease_step, "integer": self.integer}

    @classmethod
    def from_dict(cls, name, values):
        values = _strict(values, cls, f"adaptive.parameters.{name}")
        if "name" in values:
            raise ValueError("An adaptive parameter name is its mapping key, not a nested field")
        required = {"initial_range", "allowed_range", "increase_step", "decrease_step"}
        missing = required - set(values)
        if missing:
            raise ValueError(f"Missing adaptive.parameters.{name} fields: {sorted(missing)}")
        return cls(name=name, **values)


@dataclass(frozen=True)
class AdaptivePhaseSpec:
    """One step of a phased schedule: adapt ``parameter`` or hold until passing."""
    name: str
    parameter: str | None = None
    reward: Mapping | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Every adaptive phase needs a nonempty name")
        object.__setattr__(self, "name", self.name.strip())
        if self.parameter is not None and (not isinstance(self.parameter, str) or not self.parameter):
            raise ValueError(f"adaptive.phases.{self.name}.parameter must name an adaptive parameter or be null")
        if self.reward is not None:
            reward = {"expression": self.reward} if isinstance(self.reward, str) else _mapping(
                self.reward, f"adaptive.phases.{self.name}.reward")
            if set(reward) != {"expression"} or not isinstance(reward["expression"], str):
                raise ValueError(f"adaptive.phases.{self.name}.reward must contain only an expression; "
                                 "the learner assigns its revision")
            from .rewards import RewardConfig
            RewardConfig(expression=reward["expression"]).validate()
            object.__setattr__(self, "reward", _FrozenMapping(reward))

    def to_dict(self):
        value = {"name": self.name, "parameter": self.parameter}
        if self.reward is not None:
            value["reward"] = dict(self.reward)
        return value

    @classmethod
    def from_dict(cls, values):
        values = _strict(values, cls, "adaptive.phases[]")
        if "name" not in values:
            raise ValueError("Every adaptive phase needs a name")
        return cls(**values)


@dataclass(frozen=True)
class AdaptiveEvaluationConfig:
    every_transitions: int = 50_000
    distribution_episodes: int = 50
    frontier_episodes: int = 50
    seed: int = 1_000_000
    benchmark_episodes: int = 20
    benchmark_seed: int = 2_000_000
    deterministic_actor: bool = True
    success_threshold_high: float = .90
    success_threshold_low: float = .60
    passes_to_increase: int = 3
    failures_to_decrease: int = 2
    cooldown_evaluations: int = 2
    min_transitions_after_change: int = 50_000
    max_rail_hit_rate_to_increase: float = 0.
    max_rail_hit_rate_emergency: float = .10

    def __post_init__(self):
        positive = ("every_transitions", "distribution_episodes", "frontier_episodes", "benchmark_episodes",
                    "passes_to_increase", "failures_to_decrease")
        for name in positive:
            object.__setattr__(self, name, _integer(getattr(self, name), f"adaptive.evaluation.{name}", 1))
        for name in ("seed", "benchmark_seed", "cooldown_evaluations", "min_transitions_after_change"):
            object.__setattr__(self, name, _integer(getattr(self, name), f"adaptive.evaluation.{name}"))
        if self.deterministic_actor is not True:
            raise ValueError("adaptive.evaluation.deterministic_actor must be true")
        for name in ("success_threshold_high", "success_threshold_low", "max_rail_hit_rate_to_increase", "max_rail_hit_rate_emergency"):
            object.__setattr__(self, name, _fraction(getattr(self, name), f"adaptive.evaluation.{name}"))
        if self.success_threshold_low >= self.success_threshold_high:
            raise ValueError("adaptive.evaluation.success_threshold_low must be below success_threshold_high")
        if self.max_rail_hit_rate_to_increase > self.max_rail_hit_rate_emergency:
            raise ValueError("Expansion's rail-hit allowance cannot exceed the emergency threshold")
        controls_end = self.seed + self.distribution_episodes + self.frontier_episodes
        benchmark_end = self.benchmark_seed + self.benchmark_episodes
        if max(controls_end, benchmark_end) - 1 > 2**63 - 1:
            raise ValueError("Adaptive evaluation seed ranges exceed signed 64-bit seeds")
        if max(self.seed, self.benchmark_seed) < min(controls_end, benchmark_end):
            raise ValueError("Adaptive benchmark seeds must be disjoint from distribution/frontier seeds")

    def seed_sets(self):
        frontier_start = self.seed + self.distribution_episodes
        return {"distribution": list(range(self.seed, frontier_start)),
                "frontier": list(range(frontier_start, frontier_start + self.frontier_episodes)),
                "benchmark": list(range(self.benchmark_seed, self.benchmark_seed + self.benchmark_episodes))}

    def to_dict(self):
        return {item.name: getattr(self, item.name) for item in fields(self)}

    @classmethod
    def from_dict(cls, values):
        return cls(**_strict(values, cls, "adaptive.evaluation"))


@dataclass(frozen=True)
class AdaptiveFailureConfig:
    contract_range: bool = True
    rollback_actor: bool = False

    def __post_init__(self):
        _boolean(self.contract_range, "adaptive.on_failure.contract_range")
        if self.rollback_actor is not False:
            raise ValueError("adaptive.on_failure.rollback_actor must be false; ADR only changes difficulty")

    def to_dict(self):
        return {"contract_range": self.contract_range, "rollback_actor": self.rollback_actor}

    @classmethod
    def from_dict(cls, values):
        return cls(**_strict(values, cls, "adaptive.on_failure"))


@dataclass(frozen=True)
class AdaptiveTargetConfig:
    keep_training: bool = True
    freeze_ranges: bool = True

    def __post_init__(self):
        for name in ("keep_training", "freeze_ranges"):
            _boolean(getattr(self, name), f"adaptive.after_targets_reached.{name}")

    def to_dict(self):
        return {"keep_training": self.keep_training, "freeze_ranges": self.freeze_ranges}

    @classmethod
    def from_dict(cls, values):
        return cls(**_strict(values, cls, "adaptive.after_targets_reached"))


@dataclass(frozen=True)
class AdaptiveLoggingConfig:
    record_every_update: bool = True
    plot_frontier_and_distribution: bool = True

    def __post_init__(self):
        for name in ("record_every_update", "plot_frontier_and_distribution"):
            _boolean(getattr(self, name), f"adaptive.logging.{name}")

    def to_dict(self):
        return {"record_every_update": self.record_every_update,
                "plot_frontier_and_distribution": self.plot_frontier_and_distribution}

    @classmethod
    def from_dict(cls, values):
        return cls(**_strict(values, cls, "adaptive.logging"))


@dataclass(frozen=True)
class AdaptiveCurriculumConfig:
    parameters: Mapping[str, AdaptiveParameterSpec]
    enabled: bool = True
    update_ranges: bool = True
    parameter_update_policy: str = "one_at_a_time"
    fixed: Mapping = field(default_factory=dict)
    evaluation: AdaptiveEvaluationConfig = field(default_factory=AdaptiveEvaluationConfig)
    on_failure: AdaptiveFailureConfig = field(default_factory=AdaptiveFailureConfig)
    after_targets_reached: AdaptiveTargetConfig = field(default_factory=AdaptiveTargetConfig)
    logging: AdaptiveLoggingConfig = field(default_factory=AdaptiveLoggingConfig)
    phases: tuple = ()

    def __post_init__(self):
        _boolean(self.enabled, "adaptive.enabled")
        _boolean(self.update_ranges, "adaptive.update_ranges")
        if self.parameter_update_policy != "one_at_a_time":
            raise ValueError("adaptive.parameter_update_policy must be one_at_a_time")
        parameters = _mapping(self.parameters, "adaptive.parameters")
        if isinstance(self.phases, (str, bytes)) or not isinstance(self.phases, Sequence):
            raise ValueError("adaptive.phases must be a list of phases")
        phases = tuple(item if isinstance(item, AdaptivePhaseSpec) else AdaptivePhaseSpec.from_dict(item)
                       for item in self.phases)
        object.__setattr__(self, "phases", phases)
        if not phases and len(parameters) != 1:
            raise ValueError("Without adaptive.phases exactly one adaptive parameter is required; "
                             "list phases to adapt several parameters one after another")
        if phases and not parameters:
            raise ValueError("A phased adaptive schedule needs at least one adaptive parameter")
        converted = {}
        for name, value in parameters.items():
            item = value if isinstance(value, AdaptiveParameterSpec) else AdaptiveParameterSpec.from_dict(name, value)
            if item.name != name:
                raise ValueError("Adaptive parameter mapping key differs from its name")
            if item.both and not phases:
                raise ValueError(f"adaptive.parameters.{name}.movable_boundary: both requires adaptive.phases")
            converted[name] = item
        object.__setattr__(self, "parameters", _FrozenMapping(converted))
        if phases:
            names = [phase.name for phase in phases]
            if len(names) != len(set(names)):
                raise ValueError("Adaptive phase names must be distinct")
            used = [phase.parameter for phase in phases if phase.parameter is not None]
            unknown = set(used) - set(converted)
            if unknown:
                raise ValueError(f"Adaptive phases name unknown parameters: {sorted(unknown)}")
            if sorted(used) != sorted(converted) or len(used) != len(set(used)):
                raise ValueError("Every adaptive parameter must be adapted by exactly one phase")
        fixed = _mapping(self.fixed, "adaptive.fixed")
        unknown = set(fixed) - {"simulator", "environment", "reward", "randomization"}
        if unknown:
            raise ValueError(f"Unknown adaptive.fixed sections: {sorted(unknown)}")
        for section, values in fixed.items():
            if section == "reward" and isinstance(values, str):
                values = {"expression": values}
            fixed[section] = _mapping(values, f"adaptive.fixed.{section}")
        for section in ("simulator", "randomization"):
            if set(fixed.get(section, {})) & set(parameters):
                raise ValueError(f"adaptive.fixed.{section} conflicts with the adaptive owner of {sorted(set(fixed[section]) & set(parameters))}")
        object.__setattr__(self, "fixed", _freeze(fixed))
        for name, cls in (("evaluation", AdaptiveEvaluationConfig), ("on_failure", AdaptiveFailureConfig),
                          ("after_targets_reached", AdaptiveTargetConfig), ("logging", AdaptiveLoggingConfig)):
            value = getattr(self, name)
            if not isinstance(value, cls):
                object.__setattr__(self, name, cls.from_dict(value))

    @property
    def phased(self):
        return bool(self.phases)

    @property
    def parameter(self):
        """The single adapted parameter of an unphased schedule."""
        if self.phased:
            raise ValueError("A phased adaptive schedule has one parameter per phase; use phases")
        return next(iter(self.parameters.values()))

    def randomization(self, bounds=None, *, allowed=False):
        """Reset distributions of every adaptive parameter (initial, allowed or given bounds)."""
        result = {}
        for name, spec in self.parameters.items():
            pair = (bounds[name] if bounds is not None else
                    spec.allowed_range if allowed else spec.initial_range)
            result.update(spec.randomization(pair))
        return result

    def allowed_randomization(self):
        return self.randomization(allowed=True)

    def phase_reward(self, index):
        """The reward expression in force during phase ``index`` (None: unchanged)."""
        expression = None
        for phase in self.phases[:index + 1]:
            if phase.reward is not None:
                expression = phase.reward["expression"]
        return expression

    def validate_simulator(self, simulator, fixed_randomization=None):
        """Validate every allowed draw against the resolved physical schema."""
        fixed = {} if fixed_randomization is None else _mapping(fixed_randomization, "fixed randomization")
        overlap = set(fixed) & set(self.parameters)
        if overlap:
            raise ValueError(f"Static randomization conflicts with adaptive parameter ownership: {sorted(overlap)}")
        return validate_randomization(simulator, {**fixed, **self.allowed_randomization()})

    def to_dict(self):
        value = {"enabled": self.enabled, "update_ranges": self.update_ranges,
                 "parameter_update_policy": self.parameter_update_policy,
                 "parameters": {name: spec.to_dict() for name, spec in self.parameters.items()},
                 "fixed": _plain(self.fixed), "evaluation": self.evaluation.to_dict(),
                 "on_failure": self.on_failure.to_dict(), "after_targets_reached": self.after_targets_reached.to_dict(),
                 "logging": self.logging.to_dict()}
        if self.phases:  # omitted when absent so unphased configuration hashes are unchanged
            value["phases"] = [phase.to_dict() for phase in self.phases]
        return value

    @property
    def digest(self):
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    @classmethod
    def from_dict(cls, values):
        values = _strict(values, cls, "adaptive")
        if "parameters" not in values:
            raise ValueError("adaptive.parameters is required")
        return cls(**values)


__all__ = ["AdaptiveParameterSpec", "AdaptivePhaseSpec", "AdaptiveEvaluationConfig", "AdaptiveFailureConfig",
           "AdaptiveTargetConfig", "AdaptiveLoggingConfig", "AdaptiveCurriculumConfig"]
