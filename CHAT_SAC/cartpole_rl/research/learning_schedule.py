"""Declarative learning conditions, resolved identically for training and tests.

The YAML list is the complete sequence: there is no injected first stage,
required phase order, friction ramp, or generated reward. Each entry inherits
the top-level research settings and schedule defaults, never its predecessor.
This module describes and validates conditions; stage progression belongs to
the scheduler and constructing environments belongs to the environment factory.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
import math
from numbers import Integral, Real
from typing import Any, TYPE_CHECKING

from ..physics import SimulatorConfig
from ..simulators.registry import all_parameter_names, simulator_from_dict, simulator_to_dict
from .rewards import DEFAULT_REWARD_HISTORY_STEPS, RewardConfig, validate_reward

if TYPE_CHECKING:
    from .config import EnvironmentConfig, ResearchConfig


_SECTIONS = frozenset(("simulator", "environment", "reward", "gate", "randomization"))
_HISTORY_FIELDS = ("history_length", "history_stride", "recent_action_steps", "include_time", "task",
                   "reward_inputs")


class FrozenMapping(Mapping):
    """Read-only, deepcopy-safe mapping for nested frozen configuration objects."""

    __slots__ = ("_values",)

    def __init__(self, values: Mapping):
        object.__setattr__(self, "_values", dict(values))

    def __getitem__(self, key):
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __deepcopy__(self, memo):
        return self

    def __repr__(self):
        return repr(self._values)

    def __setattr__(self, name, value):
        raise TypeError("Schedule mappings are immutable")


def _freeze(value, path="value", active=None):
    active = set() if active is None else active
    if isinstance(value, (Mapping, list, tuple)):
        if id(value) in active:
            raise ValueError(f"{path} contains a cyclic YAML alias")
        active.add(id(value))
        try:
            if isinstance(value, Mapping):
                if any(not isinstance(key, str) for key in value):
                    raise ValueError(f"{path} keys must be text")
                return FrozenMapping({key: _freeze(item, f"{path}.{key}", active)
                                      for key, item in value.items()})
            return tuple(_freeze(item, f"{path}[{index}]", active)
                         for index, item in enumerate(value))
        finally:
            active.remove(id(value))
    if value is None or isinstance(value, (str, bool, Integral)):
        return int(value) if isinstance(value, Integral) and not isinstance(value, bool) else value
    if isinstance(value, Real) and math.isfinite(value):
        return float(value)
    raise ValueError(f"{path} must contain only finite numbers, text, booleans, null, lists or mappings")


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"{name} keys must be text")
    return dict(value)


def _unknown(values, allowed, name):
    extra = set(values) - set(allowed)
    if extra:
        raise ValueError(f"Unknown {name} fields: {sorted(extra)}")


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _fraction(value, name, *, strict_upper=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0 or value > 1 or (strict_upper and value == 1):
        raise ValueError(f"{name} must be in {'[0, 1)' if strict_upper else '[0, 1]'}")
    return float(value)


@dataclass(frozen=True)
class StageGateConfig:
    """One stage's independent-validation requirements and transition refill."""

    final_success_threshold: float = 0.9
    rail_hit_threshold: float = 0.0
    consecutive_passes: int = 3
    validation_episodes: int = 20
    eval_every: int = 50_000
    min_stage_steps: int = 100_000
    transition_warmup: int = 10_000

    def __post_init__(self):
        object.__setattr__(self, "final_success_threshold", _fraction(
            self.final_success_threshold, "gate.final_success_threshold"))
        object.__setattr__(self, "rail_hit_threshold", _fraction(
            self.rail_hit_threshold, "gate.rail_hit_threshold", strict_upper=True))
        for name in ("consecutive_passes", "validation_episodes", "eval_every"):
            object.__setattr__(self, name, _integer(getattr(self, name), f"gate.{name}", 1))
        for name in ("min_stage_steps", "transition_warmup"):
            object.__setattr__(self, name, _integer(getattr(self, name), f"gate.{name}"))

    @property
    def enabled(self):
        return True

    def validate_episode(self, seconds):
        if isinstance(seconds, bool) or not isinstance(seconds, Real) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("episode_seconds must be a positive finite number")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values=None):
        values = {} if values is None else _mapping(values, "gate")
        _unknown(values, {item.name for item in fields(cls)}, "gate")
        return cls(**values)


@dataclass(frozen=True)
class StageOverrides:
    simulator: Mapping = field(default_factory=dict)
    environment: Mapping = field(default_factory=dict)
    reward: Mapping = field(default_factory=dict)
    gate: Mapping = field(default_factory=dict)
    randomization: Mapping = field(default_factory=dict)

    def __post_init__(self):
        for section in _SECTIONS:
            value = getattr(self, section)
            if section == "reward" and isinstance(value, str):
                value = {"expression": value}
            value = _mapping(value, section)
            object.__setattr__(self, section, _freeze(value, section))
        _unknown(self.simulator, all_parameter_names() - {"model"}, "simulator override")
        _unknown(self.reward, {item.name for item in fields(RewardConfig)}, "reward override")
        _unknown(self.gate, {item.name for item in fields(StageGateConfig)}, "gate override")

    def to_dict(self):
        return {name: _plain(getattr(self, name)) for name in
                ("simulator", "environment", "reward", "gate", "randomization")
                if getattr(self, name)}

    @classmethod
    def from_dict(cls, values=None):
        values = {} if values is None else _mapping(values, "schedule defaults")
        _unknown(values, _SECTIONS, "schedule defaults")
        return cls(**values)


@dataclass(frozen=True)
class StageDefinition(StageOverrides):
    name: str = ""

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Every learning stage needs a nonempty name")
        object.__setattr__(self, "name", self.name.strip())

    def to_dict(self):
        return {"name": self.name, **super().to_dict()}

    @classmethod
    def from_dict(cls, values):
        values = _mapping(values, "stage")
        _unknown(values, _SECTIONS | {"name"}, "stage")
        return cls(**values)


@dataclass(frozen=True)
class ResolvedStage:
    index: int
    name: str
    simulator: SimulatorConfig
    environment: "EnvironmentConfig"
    reward: RewardConfig
    gate: StageGateConfig
    randomization: Mapping

    def __post_init__(self):
        object.__setattr__(self, "randomization", _freeze(self.randomization, "randomization"))

    def to_dict(self):
        environment = asdict(self.environment)
        if self.environment.reward_history_steps == DEFAULT_REWARD_HISTORY_STEPS:
            environment.pop("reward_history_steps")
        if not self.environment.include_time:
            environment.pop("include_time")
        from .config import drop_default_task_fields
        drop_default_task_fields(environment)
        return {"index": self.index, "name": self.name,
                "simulator": simulator_to_dict(self.simulator),
                "environment": environment,
                "reward": self.reward.to_dict(), "gate": self.gate.to_dict(),
                "randomization": _plain(self.randomization)}


def _merged(base, defaults, override):
    """Sections contain property values; each explicit property replaces whole."""
    return {**_plain(base), **_plain(defaults), **_plain(override)}


def _merged_reward(base, defaults, override):
    """Like :func:`_merged`; a layer that sets objectives without an expression
    also sets the expression to their sum (the scalar of that vector reward)."""
    from .rewards import objectives_sum
    result = _plain(base)
    for layer in (_plain(defaults), _plain(override)):
        result.update(layer)
        if layer.get("objectives") and "expression" not in layer:
            result["expression"] = objectives_sum(layer["objectives"])
    return result


@dataclass(frozen=True)
class LearningScheduleConfig:
    enabled: bool = False
    continue_after_complete: bool = True
    defaults: StageOverrides = field(default_factory=StageOverrides)
    stages: tuple[StageDefinition, ...] = ()
    mode: str = "stages"
    adaptive: object | None = None

    def __post_init__(self):
        for name in ("enabled", "continue_after_complete"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"learning_schedule.{name} must be true or false")
        if not isinstance(self.defaults, StageOverrides) or isinstance(self.defaults, StageDefinition):
            object.__setattr__(self, "defaults", StageOverrides.from_dict(self.defaults))
        if isinstance(self.stages, (str, bytes)) or not isinstance(self.stages, Sequence):
            raise ValueError("learning_schedule.stages must be a list")
        if self.mode not in ("stages", "adaptive"):
            raise ValueError("learning_schedule.mode must be stages or adaptive")
        if self.adaptive is not None:
            from .adaptive_config import AdaptiveCurriculumConfig
            if not isinstance(self.adaptive, AdaptiveCurriculumConfig):
                object.__setattr__(self, "adaptive", AdaptiveCurriculumConfig.from_dict(self.adaptive))
        if self.mode == "adaptive":
            if self.adaptive is None or self.stages:
                raise ValueError("Adaptive mode needs learning_schedule.adaptive and no fixed stages")
            if self.enabled and not self.adaptive.enabled:
                raise ValueError("An enabled adaptive schedule requires adaptive.enabled: true; use update_ranges: false to freeze it")
            for section in ("simulator", "randomization"):
                overlap = set(getattr(self.defaults, section)) & set(self.adaptive.parameters)
                if overlap:
                    raise ValueError(f"schedule.defaults.{section} conflicts with adaptive ownership: {sorted(overlap)}")
        elif self.adaptive is not None:
            raise ValueError("Set learning_schedule.mode: adaptive to use the adaptive configuration")
        if self.enabled and self.mode == "stages" and not self.stages:
            raise ValueError("An enabled learning_schedule needs at least one explicit stage")
        if len(self.stages) > 1000:
            raise ValueError("learning_schedule.stages may contain at most 1000 entries")
        stages = tuple(item if isinstance(item, StageDefinition) else StageDefinition.from_dict(item)
                       for item in self.stages)
        if len({item.name for item in stages}) != len(stages):
            raise ValueError("Learning stage names must be unique")
        object.__setattr__(self, "stages", stages)

    @classmethod
    def from_dict(cls, values=None):
        values = {} if values is None else _mapping(values, "learning_schedule")
        _unknown(values, {item.name for item in fields(cls)}, "learning_schedule")
        return cls(**values)

    def to_dict(self):
        result = {"enabled": self.enabled, "continue_after_complete": self.continue_after_complete,
                "defaults": self.defaults.to_dict(),
                "stages": [stage.to_dict() for stage in self.stages]}
        if self.mode == "adaptive":
            result.update(mode="adaptive", adaptive=self.adaptive.to_dict())
            result.pop("stages")
        return result

    @property
    def is_adaptive(self):
        return self.enabled and self.mode == "adaptive"

    @property
    def stage_count(self):
        return 1 if self.mode == "adaptive" else len(self.stages)

    def bind_defaults(self, config: "ResearchConfig"):
        """Freeze original reward inheritance before live tuning changes it.

        The complete default remains normal visible YAML. Calling this again
        when replacing the active reward is harmless: already-bound defaults
        take precedence over that later active expression and revision.
        """
        if not self.enabled:
            return self
        reward = _merged(config.reward.to_dict(), self.defaults.reward, {})
        RewardConfig(**reward).validate()
        defaults = replace(self.defaults, reward=reward)
        return replace(self, defaults=defaults)

    def resolve(self, config: "ResearchConfig", index: int) -> ResolvedStage:
        """Resolve and validate a complete condition without changing ``config``."""
        index = _integer(index, "stage index")
        if self.mode == "adaptive":
            if index != 0:
                raise ValueError("An adaptive schedule has one continuously adjusted condition")
            return self.resolve_adaptive(config)
        if index >= len(self.stages):
            raise ValueError("Stage index is outside learning_schedule.stages")
        stage = self.stages[index]
        try:
            return self._resolve(config, index, stage)
        except (ValueError, TypeError) as error:
            raise ValueError(f"learning_schedule.stages[{index}] ({stage.name}): {error}") from error

    def resolve_adaptive(self, config, bounds=None, *, allowed=False, phase=None):
        """Resolve constants plus a frozen reset distribution, without mutation.

        A phased schedule randomizes every adaptive parameter; ``phase``
        (default: the first) selects the reward in force for that phase.
        """
        if self.mode != "adaptive" or self.adaptive is None:
            raise ValueError("This is not an adaptive schedule")
        if self.adaptive.phased:
            return self._resolve_phased(config, bounds, allowed=allowed, phase=phase)
        spec = self.adaptive.parameter
        pair = spec.allowed_range if allowed else spec.initial_range
        if bounds is not None:
            if set(bounds) != {spec.name}:
                raise ValueError("Adaptive bounds must name exactly the configured parameter")
            pair = bounds[spec.name]
            if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                    any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in pair) or
                    pair[0] != spec.initial_range[0] or not pair[0] <= pair[1] <= spec.allowed_range[1]):
                raise ValueError("Adaptive current bounds must preserve the fixed lower boundary and allowed envelope")
            if spec.integer and any(int(v) != v for v in pair):
                raise ValueError("Adaptive integer bounds must be whole numbers")
        fixed = self.adaptive.to_dict()["fixed"]
        randomization = {**fixed.get("randomization", {}), **spec.randomization(pair)}
        definition = StageDefinition.from_dict({**fixed, "name": f"Adaptive {spec.name}",
                                                "randomization": randomization})
        return self._resolve(config, 0, definition)

    def _resolve_phased(self, config, bounds, *, allowed, phase):
        adaptive = self.adaptive
        phase = 0 if phase is None else _integer(phase, "adaptive phase")
        if phase >= len(adaptive.phases):
            raise ValueError("Adaptive phase index is outside adaptive.phases")
        if bounds is not None:
            if set(bounds) != set(adaptive.parameters):
                raise ValueError("Adaptive bounds must name every configured adaptive parameter")
            for name, spec in adaptive.parameters.items():
                pair = bounds[name]
                if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
                        any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in pair) or
                        not spec.allowed_range[0] <= pair[0] <= pair[1] <= spec.allowed_range[1]):
                    raise ValueError(f"Adaptive bounds for {name} must be ordered and inside the allowed envelope")
                if spec.both:
                    if not pair[0] <= spec.initial_range[0] or not pair[1] >= spec.initial_range[1]:
                        raise ValueError(f"Adaptive bounds for {name} must contain its initial range")
                elif pair[0] != spec.initial_range[0]:
                    raise ValueError(f"Adaptive bounds for {name} must preserve the fixed lower boundary")
                if spec.integer and any(int(v) != v for v in pair):
                    raise ValueError("Adaptive integer bounds must be whole numbers")
        fixed = adaptive.to_dict()["fixed"]
        randomization = {**fixed.get("randomization", {}), **adaptive.randomization(bounds, allowed=allowed)}
        values = {**fixed, "name": f"Adaptive phase {adaptive.phases[phase].name}", "randomization": randomization}
        expression = adaptive.phase_reward(phase)
        if expression is not None:
            values["reward"] = {**fixed.get("reward", {}), "expression": expression}
        return self._resolve(config, 0, StageDefinition.from_dict(values))

    def _resolve(self, config, index, stage):
        from .domain_randomization import (maximum_delay, parameter_bounds,
                                          validate_randomization, validation_configs)

        defaults = self.defaults
        sim_values = _merged(simulator_to_dict(config.simulator), defaults.simulator, stage.simulator)
        simulator = simulator_from_dict(sim_values)
        env_values = _merged(asdict(config.environment), defaults.environment, stage.environment)
        _unknown(env_values, {item.name for item in fields(config.environment)}, "environment override")
        environment = config.effective_environment(type(config.environment)(**env_values))
        environment.validate(simulator)
        for name in _HISTORY_FIELDS:
            if getattr(environment, name) != getattr(config.environment, name):
                raise ValueError(f"environment.{name} must keep the top-level policy observation layout; "
                                 "change that top-level value for the whole experiment")
        if environment.reward_history_steps != config.environment.reward_history_steps:
            raise ValueError("environment.reward_history_steps must keep the top-level replay history layout; "
                             "choose one capacity for the whole experiment")
        reward = RewardConfig(**_merged_reward(config.reward.to_dict(), defaults.reward, stage.reward)).validate()
        gate_defaults = {**StageGateConfig().to_dict(), "validation_episodes": config.evaluation.episodes}
        gate = StageGateConfig.from_dict(_merged(gate_defaults, defaults.gate, stage.gate))
        gate.validate_episode(environment.episode_seconds)
        if environment.success_hold_seconds > environment.episode_seconds:
            raise ValueError("success_hold_seconds cannot exceed this stage's episode_seconds")
        randomization = _merged({}, defaults.randomization, stage.randomization)
        randomization = {name: value for name, value in randomization.items() if value is not None}
        randomization = validate_randomization(simulator, randomization)
        # Array shapes/action history must cover every possible episode, not
        # merely the base value shown beside the per-episode distributions.
        delay = maximum_delay(simulator, randomization)
        minimum_position, _ = parameter_bounds(simulator, randomization, "position_limit")
        environment.validate(replace(simulator, input_delay_samples=delay,
                                     input_delay_range=None, position_limit=minimum_position))
        if environment.position_tolerance(simulator) > minimum_position - environment.operating_clearance:
            raise ValueError("success_cart_position must fit inside every randomized operating boundary")
        for possible in validation_configs(simulator, randomization):
            validate_reward(reward, possible, maximum_steps=int(round(
                environment.episode_seconds / possible.control_dt)),
                history_steps=environment.reward_history_steps)
        return ResolvedStage(index, stage.name, simulator, environment, reward, gate, randomization)

    def validate(self, config: "ResearchConfig"):
        if self.mode == "adaptive":
            self.resolve_adaptive(config)
            self.resolve_adaptive(config, allowed=True)
            # Each phase reward must hold over the whole allowed envelope.
            for phase in range(1, len(self.adaptive.phases)):
                self.resolve_adaptive(config, allowed=True, phase=phase)
        for index in range(len(self.stages)):
            self.resolve(config, index)
        return self


__all__ = ["LearningScheduleConfig", "StageDefinition", "StageOverrides",
           "StageGateConfig", "ResolvedStage"]
