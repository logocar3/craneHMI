"""Pure configuration for finite-horizon, constrained lexicographic SAC.

These settings define the task and its priority controller. They are separate
from the ordinary SAC optimizer settings and are fixed for a run. Evaluation
admission always requires every sampled balancing-window point to satisfy both
hard limits; nonzero training cost budgets do not relax that admission rule.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from collections.abc import Mapping


SOFT_OBJECTIVES = ("x", "phi", "u")
COST_NAMES = ("angle", "position", "x", "phi", "u")


def _finite(value, name, minimum=0.0, maximum=None, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"multiobjective.{name} must be finite")
    below_minimum = value <= minimum if positive else value < minimum
    if below_minimum:
        relation = ">" if positive else ">="
        raise ValueError(f"multiobjective.{name} must be {relation} {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"multiobjective.{name} must be <= {maximum}")


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"multiobjective.{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class MultiobjectiveConfig:
    # A complete final window uses the last ceil(window_seconds / dt)
    # post-step samples. The initial/reset sample is never in that window.
    window_seconds: float = 2.0
    angle_limit_deg: float = 10.0
    position_limit: float = 0.3
    x_reference: float = 0.3
    angle_reference_deg: float = 10.0
    u_reference: float = 10.0
    signal_source: str = "state"
    objective_order: tuple[str, ...] = SOFT_OBJECTIVES
    objective_tolerances: dict[str, float] = field(
        default_factory=lambda: {"x": 0.02, "phi": 0.02, "u": 0.01})

    # Independent evaluation controls phase changes. Tolerances are fixed to
    # a captured baseline when a priority is protected, never pairwise drift.
    qualification_checks: int = 3
    objective_patience: int = 5
    min_phase_steps: int = 100_000
    objective_min_delta: float = 0.001
    refine_after_curriculum: bool = True
    rollback_on_failure: bool = True

    # Costs are a fraction/mean of the final window. Gamma=1 preserves that
    # finite-horizon undiscounted definition; dense reward retains SAC gamma.
    cost_gamma: float = 1.0
    angle_violation_budget: float = 0.0
    position_violation_budget: float = 0.0
    dual_learning_rate: float = 0.05
    dual_initial: float = 1.0
    dual_max: float = 1000.0
    project_constraints: bool = True
    projection_iterations: int = 20
    projection_tolerance: float = 1e-8
    failure_soft_cost: float = 1.0

    def __post_init__(self):
        if isinstance(self.objective_order, (tuple, list)):
            object.__setattr__(self, "objective_order", tuple(self.objective_order))
        if isinstance(self.objective_tolerances, Mapping):
            object.__setattr__(self, "objective_tolerances", dict(self.objective_tolerances))

    def validate(self, *, episode_seconds=None, control_dt=None, physical_position_limit=None):
        for name in ("window_seconds", "position_limit", "x_reference", "angle_reference_deg", "u_reference"):
            _finite(getattr(self, name), name, positive=True)
        _finite(self.angle_limit_deg, "angle_limit_deg", maximum=180.0, positive=True)
        if self.signal_source not in ("state", "measurement"):
            raise ValueError("multiobjective.signal_source must be state or measurement")
        if (not isinstance(self.objective_order, tuple) or len(self.objective_order) != 3 or
                any(not isinstance(value, str) for value in self.objective_order) or
                set(self.objective_order) != set(SOFT_OBJECTIVES)):
            raise ValueError("multiobjective.objective_order must contain x, phi and u exactly once")
        if (not isinstance(self.objective_tolerances, Mapping) or
                set(self.objective_tolerances) != set(SOFT_OBJECTIVES)):
            raise ValueError("multiobjective.objective_tolerances must define x, phi and u")
        for name, value in self.objective_tolerances.items():
            _finite(value, f"objective_tolerances.{name}")
        for name in ("qualification_checks", "objective_patience", "projection_iterations"):
            _integer(getattr(self, name), name)
        _integer(self.min_phase_steps, "min_phase_steps", 0)
        _finite(self.objective_min_delta, "objective_min_delta")
        for name in ("refine_after_curriculum", "rollback_on_failure", "project_constraints"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"multiobjective.{name} must be boolean")
        _finite(self.cost_gamma, "cost_gamma", maximum=1.0, positive=True)
        for name in ("angle_violation_budget", "position_violation_budget"):
            _finite(getattr(self, name), name, maximum=1.0)
        _finite(self.dual_learning_rate, "dual_learning_rate", positive=True)
        _finite(self.dual_initial, "dual_initial")
        _finite(self.dual_max, "dual_max", positive=True)
        if self.dual_initial > self.dual_max:
            raise ValueError("multiobjective.dual_initial cannot exceed dual_max")
        _finite(self.projection_tolerance, "projection_tolerance")
        _finite(self.failure_soft_cost, "failure_soft_cost", positive=True)
        if episode_seconds is not None:
            _finite(episode_seconds, "episode_seconds", positive=True)
            if self.window_seconds > episode_seconds:
                raise ValueError("multiobjective.window_seconds cannot exceed the episode horizon")
        if control_dt is not None:
            _finite(control_dt, "control_dt", positive=True)
            if episode_seconds is not None:
                horizon = round(episode_seconds / control_dt)
                # Same mathematical sampling definition as the evaluator.
                window = math.ceil(self.window_seconds / control_dt - 1e-12)
                if horizon < 1 or window < 1 or window > horizon:
                    raise ValueError("The balancing window must fit inside the sampled episode horizon")
        if physical_position_limit is not None:
            _finite(physical_position_limit, "physical_position_limit", positive=True)
            if self.position_limit > physical_position_limit:
                raise ValueError("The balancing position limit cannot exceed the physical rail limit")
        return self

    def to_dict(self):
        values = asdict(self)
        values["objective_order"] = list(self.objective_order)
        return values

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, Mapping):
            raise ValueError("multiobjective must be a mapping")
        try:
            result = cls(**dict(values))
        except TypeError as error:
            raise ValueError(f"Invalid multiobjective settings: {error}") from error
        return result.validate()

    @property
    def digest(self):
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def angle_limit(self):
        return math.radians(self.angle_limit_deg)

    @property
    def angle_reference(self):
        return math.radians(self.angle_reference_deg)


__all__ = ["MultiobjectiveConfig", "SOFT_OBJECTIVES", "COST_NAMES"]
