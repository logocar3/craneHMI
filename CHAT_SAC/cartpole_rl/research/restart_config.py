"""Strict, tensor-free settings for prioritized simulator-state restarts.

The feature is disabled unless ``enabled: true``. A disabled default block is
omitted from canonical serialization so existing experiments keep their
configuration identity. See docs/STATE_RESTARTS.md.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
from typing import Any, Mapping

MAX_SEED = 2**63 - 1


def _integer(value, name, minimum, maximum=None):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum or (
            maximum is not None and value > maximum):
        bound = f" and <= {maximum}" if maximum is not None else ""
        raise ValueError(f"state_restarts.{name} must be an integer >= {minimum}{bound}")


def _number(value, name, *, minimum=None, maximum=None, positive=False, below_max=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"state_restarts.{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"state_restarts.{name} must be positive")
    if minimum is not None and value < minimum:
        raise ValueError(f"state_restarts.{name} must be >= {minimum}")
    if maximum is not None and (value >= maximum if below_max else value > maximum):
        raise ValueError(f"state_restarts.{name} must be {'<' if below_max else '<='} {maximum}")


def _vector(value, name, *, positive):
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"state_restarts.{name} must contain exactly four numbers")
    for item in value:
        _number(item, name, positive=positive, minimum=None if positive else 0.0)
    return tuple(float(item) for item in value)


@dataclass(frozen=True)
class StateRestartConfig:
    enabled: bool = False
    probability: float = 0.25
    capacity: int = 2048
    capture_every_transitions: int = 5000
    max_candidates_per_capture: int = 16
    warmup_transitions: int = 10000
    min_remaining_seconds: float = 2.0
    extra_clearance: float = 0.02
    cell_widths: tuple[float, ...] = (0.05, 0.5, 0.2617993877991494, 1.0)
    quality_weights: tuple[float, ...] = (1.0, 0.25, 0.1, 0.1)
    position_scale: float = 0.2
    velocity_scale: float = 1.0
    angular_velocity_scale: float = 3.0
    min_quality: float = 0.15
    priority_exponent: float = 1.0
    visit_penalty: float = 0.5
    uniform_fraction: float = 0.2
    seed: int = 1337

    def __post_init__(self):
        for name in ("cell_widths", "quality_weights"):
            value = getattr(self, name)
            if isinstance(value, list):
                object.__setattr__(self, name, tuple(value))

    def validate(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("state_restarts.enabled must be boolean")
        _number(self.probability, "probability", minimum=0.0, maximum=1.0, below_max=True)
        _integer(self.capacity, "capacity", 1, 100000)
        _integer(self.capture_every_transitions, "capture_every_transitions", 1)
        _integer(self.max_candidates_per_capture, "max_candidates_per_capture", 1, 1024)
        _integer(self.warmup_transitions, "warmup_transitions", 0)
        _number(self.min_remaining_seconds, "min_remaining_seconds", positive=True)
        _number(self.extra_clearance, "extra_clearance", minimum=0.0)
        _vector(self.cell_widths, "cell_widths", positive=True)
        weights = _vector(self.quality_weights, "quality_weights", positive=False)
        if not sum(weights) > 0 or not math.isfinite(sum(weights)):
            raise ValueError("state_restarts.quality_weights must have a finite positive total")
        for name in ("position_scale", "velocity_scale", "angular_velocity_scale"):
            _number(getattr(self, name), name, positive=True)
        _number(self.min_quality, "min_quality", minimum=0.0, maximum=1.0)
        _number(self.priority_exponent, "priority_exponent", minimum=0.0)
        _number(self.visit_penalty, "visit_penalty", minimum=0.0)
        _number(self.uniform_fraction, "uniform_fraction", minimum=0.0, maximum=1.0)
        _integer(self.seed, "seed", 0, MAX_SEED)
        return self

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["cell_widths"] = list(self.cell_widths)
        values["quality_weights"] = list(self.quality_weights)
        return values

    @classmethod
    def from_dict(cls, values: Mapping[str, Any] | None):
        if values is None:
            return cls()
        if not isinstance(values, Mapping):
            raise ValueError("state_restarts must be a mapping")
        unknown = set(values) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown state_restarts settings: {sorted(unknown)}")
        result = cls(**dict(values))
        for name in ("cell_widths", "quality_weights"):
            value = getattr(result, name)
            if not isinstance(value, tuple):
                raise ValueError(f"state_restarts.{name} must contain exactly four numbers")
        return result.validate()

    def effective_seed(self, training_seed: int) -> int:
        return (int(training_seed) + int(self.seed)) % 2**63


def required_remaining_steps(config: StateRestartConfig, *, success_hold_seconds: float, control_dt: float) -> int:
    """Remaining control steps a captured state must leave before the horizon.

    The extra control sample keeps a captured state outside the final balancing
    window, so a restart always contains a complete window.
    """
    seconds = max(float(config.min_remaining_seconds), float(success_hold_seconds) + float(control_dt))
    return math.ceil(seconds / float(control_dt) - 1e-9)


def history_steps(*, history_length: int, history_stride: int, reward_history_steps: int) -> int:
    """Elapsed steps needed before histories contain only genuine samples."""
    return max((int(history_length) - 1) * int(history_stride), int(reward_history_steps), 1)


__all__ = ["StateRestartConfig", "required_remaining_steps", "history_steps"]
