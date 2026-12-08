"""An explicit delay, friction, and reward curriculum for the research learner.

This module defines the stages and their shared success gate. It does not
advance stages on its own: ``CurriculumState`` requires independent successful
evaluation batches before the runner can move to the next entry. Delay and
friction ranges describe distributions sampled once at each episode reset.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from numbers import Integral, Real
from typing import Any, Mapping, Sequence

from ..physics import SimulatorConfig
from .rewards import RewardConfig


def _number(value: Any, name: str, minimum: float, maximum: float | None = None,
            *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if (value <= minimum if positive else value < minimum) or (maximum is not None and value > maximum):
        bound = ">" if positive else ">="
        raise ValueError(f"{name} must be {bound} {minimum}" +
                         (f" and <= {maximum}" if maximum is not None else ""))
    return float(value)


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _sequence(value: Any, name: str) -> tuple:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ValueError(f"{name} must be a nonempty array")
    if len(value) > 1000:
        raise ValueError(f"{name} must contain at most 1000 entries")
    return tuple(value)


@dataclass(frozen=True)
class StageSpec:
    """One immutable, fully specified training and validation condition."""

    index: int
    name: str
    phase: str
    delay_range: tuple[int, int]
    friction_range: tuple[float, float]
    penalty_fraction: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["delay_range"] = list(self.delay_range)
        result["friction_range"] = list(self.friction_range)
        return result


@dataclass(frozen=True)
class StagedCurriculumConfig:
    """A configurable sequence with separately gated difficulty increments.

    The base stage has no delay or friction. Delay ranges are introduced first;
    the last range remains active during friction and reward stages. Friction
    multipliers are relative to the simulator's configured physical target,
    including its directional and ageing factors. All stages share the same
    independently seeded final-hold gate. Counts are aggregate transitions.

    ``continue_after_complete`` makes final qualification a milestone, allowing
    the runner to keep training until ``training.total_transitions`` is reached.
    Existing configurations do not enable this curriculum automatically.
    """

    enabled: bool = False
    delay_ranges: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (1, 3))
    friction_upper_bounds: tuple[float, ...] = (0.1, 0.2, 0.35, 0.5, 0.7, 1.0)
    friction_lower_ratio: float = 0.5
    penalty_fractions: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5,
                                           0.6, 0.7, 0.8, 0.9, 1.0)
    input_penalty_max: float = 0.01
    edge_penalty_max: float = 0.1
    edge_soft_zone: float = 0.1
    terminal_penalty: float = 10.0
    reward_reference_dt: float = 0.02
    final_success_threshold: float = 0.9
    rail_hit_threshold: float = 0.0
    consecutive_passes: int = 3
    validation_episodes: int = 20
    eval_every: int = 50_000
    min_stage_steps: int = 100_000
    transition_warmup: int = 10_000
    continue_after_complete: bool = True

    def __post_init__(self) -> None:
        for name in ("enabled", "continue_after_complete"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"staged_curriculum.{name} must be true or false")
        ranges = []
        for entry in _sequence(self.delay_ranges, "delay_ranges"):
            pair = _sequence(entry, "delay range")
            if len(pair) != 2:
                raise ValueError("Every delay range must be [minimum, maximum]")
            low, high = (_integer(value, "delay sample count") for value in pair)
            if low > high or high == 0:
                raise ValueError("Delay ranges need 0 <= minimum <= maximum and maximum > 0")
            if ranges and (high < ranges[-1][1] or (low, high) == ranges[-1]):
                raise ValueError("Delay stages must have nondecreasing upper bounds and distinct consecutive ranges")
            ranges.append((low, high))
        object.__setattr__(self, "delay_ranges", tuple(ranges))
        for name in ("friction_upper_bounds", "penalty_fractions"):
            values = tuple(_number(value, name, 0.0, 1.0, positive=True)
                           for value in _sequence(getattr(self, name), name))
            if any(right <= left for left, right in zip(values, values[1:])):
                raise ValueError(f"{name} must be strictly increasing")
            object.__setattr__(self, name, values)
        object.__setattr__(self, "friction_lower_ratio",
                           _number(self.friction_lower_ratio, "friction_lower_ratio", 0.0, 1.0))
        for name in ("input_penalty_max", "edge_penalty_max", "terminal_penalty"):
            object.__setattr__(self, name, _number(getattr(self, name), name, 0.0, 1e12))
        for name in ("edge_soft_zone", "reward_reference_dt"):
            object.__setattr__(self, name, _number(getattr(self, name), name, 0.0, 1e12, positive=True))
        object.__setattr__(self, "final_success_threshold",
                           _number(self.final_success_threshold, "final_success_threshold", 0.0, 1.0, positive=True))
        object.__setattr__(self, "rail_hit_threshold",
                           _number(self.rail_hit_threshold, "rail_hit_threshold", 0.0, 1.0))
        if self.rail_hit_threshold == 1.0:
            raise ValueError("rail_hit_threshold must be less than 1")
        for name in ("consecutive_passes", "validation_episodes", "eval_every"):
            object.__setattr__(self, name, _integer(getattr(self, name), name, 1))
        for name in ("min_stage_steps", "transition_warmup"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))

    def stages(self) -> tuple[StageSpec, ...]:
        stages = [StageSpec(0, "Swing-up without friction or delay", "base", (0, 0), (0.0, 0.0))]
        for low, high in self.delay_ranges:
            stages.append(StageSpec(len(stages), f"Delay {low}-{high} samples", "delay",
                                    (low, high), (0.0, 0.0)))
        for upper in self.friction_upper_bounds:
            lower = self.friction_lower_ratio * upper
            stages.append(StageSpec(len(stages), f"Friction {lower:g}-{upper:g} of target", "friction",
                                    self.delay_ranges[-1], (lower, upper)))
        final_friction = (self.friction_lower_ratio * self.friction_upper_bounds[-1],
                          self.friction_upper_bounds[-1])
        for fraction in self.penalty_fractions:
            stages.append(StageSpec(len(stages), f"Edge and input penalties {fraction:.0%}", "penalty",
                                    self.delay_ranges[-1], final_friction, fraction))
        return tuple(stages)

    def stage(self, index: int) -> StageSpec:
        index = _integer(index, "stage index")
        stages = self.stages()
        if index >= len(stages):
            raise ValueError("stage index is outside the configured staged curriculum")
        return stages[index]

    def scales(self) -> tuple[float, ...]:
        """Compatibility with CurriculumState; stage identity is the index.

        Repeated friction upper bounds are intentional: delay and reward
        stages also require independent gates. Use ``stage(index)`` for their
        complete dynamics and reward specification.
        """
        return tuple(stage.friction_range[1] for stage in self.stages())

    def validate_episode(self, seconds: float) -> None:
        seconds = _number(seconds, "episode_seconds", 0.0, positive=True)
        if self.enabled and seconds < 4.0:
            raise ValueError("Staged curriculum requires episode_seconds >= 4 for swing-up and the final hold")

    def validate_target(self, simulator: SimulatorConfig, operating_clearance: float) -> None:
        clearance = _number(operating_clearance, "operating_clearance", 0.0)
        operating_limit = simulator.position_limit - clearance
        if operating_limit <= 0:
            raise ValueError("operating_clearance must be less than position_limit")
        if self.edge_soft_zone > operating_limit:
            raise ValueError("edge_soft_zone cannot exceed the operating position limit")

    def reward_for_stage(self, index: int, simulator: SimulatorConfig,
                         operating_clearance: float, *, revision: int = 0) -> RewardConfig:
        """Build a safe editable reward with costs only in the penalty phase.

        The soft edge cost rises quadratically over ``edge_soft_zone`` inside
        the operating boundary, then saturates. The simulator enforces that
        boundary separately; a reward penalty cannot guarantee clearance.
        """
        stage = self.stage(index)
        self.validate_target(simulator, operating_clearance)
        terms = ["0.5 * (1 + cos(phi))"]
        if stage.penalty_fraction and self.input_penalty_max:
            coefficient = stage.penalty_fraction * self.input_penalty_max
            terms.append(f"- {coefficient:.15g} * action**2")
        if stage.penalty_fraction and self.edge_penalty_max:
            onset = simulator.position_limit - operating_clearance - self.edge_soft_zone
            coefficient = stage.penalty_fraction * self.edge_penalty_max
            terms.append(f"- {coefficient:.15g} * clip((abs(x) - {onset:.15g}) / "
                         f"{self.edge_soft_zone:.15g}, 0, 1)**2")
        expression = (f"(dt / {self.reward_reference_dt:.15g}) * ({' '.join(terms)}) "
                      f"- {self.terminal_penalty:.15g} * terminated")
        return RewardConfig(expression=expression, revision=revision).validate()

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["delay_ranges"] = [list(pair) for pair in self.delay_ranges]
        result["friction_upper_bounds"] = list(self.friction_upper_bounds)
        result["penalty_fractions"] = list(self.penalty_fractions)
        return result

    @classmethod
    def from_dict(cls, values: Mapping[str, Any] | None) -> "StagedCurriculumConfig":
        if values is None:
            return cls()
        if not isinstance(values, Mapping):
            raise ValueError("staged_curriculum must be a mapping")
        try:
            return cls(**dict(values))
        except TypeError as error:
            raise ValueError(f"Invalid staged curriculum settings: {error}") from error
