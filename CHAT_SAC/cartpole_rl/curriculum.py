"""Success-gated friction curriculum, independent of the learning library.

The target is the user's full simulator configuration. A scale of zero removes
every modeled friction term and bypasses stick/slip integration; a scale of one
reproduces the target exactly, including directional and age multipliers.

This module schedules difficulty. It neither reads simulator state nor adds a
curriculum variable to policy observations. A budget or elapsed time can make
another validation due, but can never make a stage pass.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal
import math
from numbers import Integral, Real
from typing import Any, Mapping, Sequence

from .physics import DIRECTIONAL_FIELDS, SimulatorConfig


FRICTION_FIELDS = (
    "cart_viscous", "cart_coulomb", "cart_static", "pole_viscous", "pole_coulomb",
)
# Optional per-direction values (None = shared) scale with the shared terms.
OPTIONAL_FRICTION_FIELDS = DIRECTIONAL_FIELDS


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class CurriculumConfig:
    """Settings for successive independently validated friction stages.

    ``eval_every`` and ``min_stage_steps`` count replay transitions, not wall
    time. Checks use fresh held-out seeds and must be separated by training.
    Defaults require at least 18/20 final successful holds, no rail contact,
    in each of three consecutive batches at the same friction level.

    The runner clears old-dynamics replay when friction increases and uses
    ``transition_warmup`` fresh transitions before further gradient updates.
    That operational choice is implemented by the runner, not this scheduler.
    """

    enabled: bool = False
    increment: float = 0.1
    final_success_threshold: float = 0.9
    rail_hit_threshold: float = 0.0
    consecutive_passes: int = 3
    validation_episodes: int = 20
    eval_every: int = 50_000
    min_stage_steps: int = 50_000
    transition_warmup: int = 10_000

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("curriculum.enabled must be true or false")
        for name in ("increment", "final_success_threshold", "rail_hit_threshold"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        # Limit accidental schedules with billions of essentially equal stages.
        if not 0.0001 <= self.increment <= 1.0:
            raise ValueError("increment must be in [0.0001, 1], giving at most 10001 stages")
        if not 0.0 < self.final_success_threshold <= 1.0:
            raise ValueError("final_success_threshold must be in (0, 1]")
        if not 0.0 <= self.rail_hit_threshold < 1.0:
            raise ValueError("rail_hit_threshold must be in [0, 1)")
        for name in ("consecutive_passes", "validation_episodes", "eval_every"):
            object.__setattr__(self, name, _integer(getattr(self, name), name, 1))
        for name in ("min_stage_steps", "transition_warmup"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))

    def scales(self) -> tuple[float, ...]:
        """Return a monotonic 0-to-1 schedule, including a shorter final step."""
        increment = Decimal(str(self.increment))
        value = Decimal(0)
        result = []
        while value < 1:
            result.append(float(value))
            value += increment
        result.append(1.0)
        return tuple(result)

    def validate_episode(self, seconds: float) -> None:
        duration = _finite(seconds, "episode_seconds")
        if duration <= 0.0:
            raise ValueError("episode_seconds must be positive")
        if self.enabled and duration < 4.0:
            raise ValueError("Friction curriculum requires episode_seconds >= 4 to allow swing-up and a final 2-second hold")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any] | None) -> "CurriculumConfig":
        if values is None:
            return cls()
        if not isinstance(values, Mapping):
            raise ValueError("curriculum must be a JSON object")
        try:
            return cls(**dict(values))
        except TypeError as error:
            raise ValueError(f"Invalid curriculum settings: {error}") from error


def scale_friction(target: SimulatorConfig, scale: float) -> SimulatorConfig:
    """Scale only the five modeled friction coefficients relative to target.

    Direction and age factors remain in target's original representation and
    therefore act once, on the scaled baseline. No motor, force, timing, rail,
    sensor or observation parameter is changed.
    """
    if not isinstance(target, SimulatorConfig):
        raise TypeError("target must be a SimulatorConfig")
    scale = _finite(scale, "friction scale")
    if scale < 0.0:
        raise ValueError("friction scale must be nonnegative (1 = target, above 1 = more friction)")
    if scale == 1.0:
        return target
    values = {name: getattr(target, name) * scale for name in FRICTION_FIELDS}
    # Optional per-direction values scale with the shared terms.
    for name in OPTIONAL_FRICTION_FIELDS:
        if getattr(target, name) is not None:
            values[name] = getattr(target, name) * scale
    values["friction_mode"] = "smooth" if scale == 0.0 else target.friction_mode
    return replace(target, **values)


@dataclass(frozen=True)
class GateDecision:
    """A scheduler decision, not a claim that reinforcement learning succeeded."""

    action: str
    counted: bool
    passed: bool | None
    reason: str
    scale: float
    next_scale: float | None
    streak: int
    total_checks: int


@dataclass
class CurriculumState:
    """Checkpointable progress for a single immutable curriculum definition.

    ``observe`` qualifies the current stage but does not switch its physics.
    The runner can first save the passed checkpoint with its current config,
    then call ``advance`` and replace/reset the environment and replay buffer.
    Global consumed IDs and seeds survive stage changes and process resumes.
    """

    stage_index: int = 0
    stage_started_step: int = 0
    passed_checks: int = 0
    total_checks: int = 0
    last_eval_step: int | None = None
    last_eval_id: str | None = None
    stage_passed: bool = False
    complete: bool = False
    used_eval_ids: tuple[str, ...] = field(default_factory=tuple)
    used_seeds: tuple[int, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for name in ("stage_index", "stage_started_step", "passed_checks", "total_checks"):
            setattr(self, name, _integer(getattr(self, name), name))
        if self.last_eval_step is not None:
            self.last_eval_step = _integer(self.last_eval_step, "last_eval_step")
        if not isinstance(self.stage_passed, bool) or not isinstance(self.complete, bool):
            raise ValueError("stage_passed and complete must be booleans")
        if isinstance(self.used_eval_ids, (str, bytes)) or not isinstance(self.used_eval_ids, Sequence):
            raise ValueError("used_eval_ids must be an array of IDs")
        if any(not isinstance(value, str) or not value for value in self.used_eval_ids):
            raise ValueError("used_eval_ids must contain nonempty strings")
        self.used_eval_ids = tuple(self.used_eval_ids)
        if isinstance(self.used_seeds, (str, bytes)) or not isinstance(self.used_seeds, Sequence):
            raise ValueError("used_seeds must be an array of nonnegative seeds")
        self.used_seeds = tuple(_integer(value, "used seed") for value in self.used_seeds)
        self.validate()

    def validate(self, config: CurriculumConfig | None = None) -> None:
        if len(set(self.used_eval_ids)) != len(self.used_eval_ids):
            raise ValueError("A validation ID appears more than once in curriculum state")
        if len(set(self.used_seeds)) != len(self.used_seeds):
            raise ValueError("A validation seed appears more than once in curriculum state")
        if len(self.used_eval_ids) != self.total_checks:
            raise ValueError("total_checks must match the number of consumed validation IDs")
        if self.passed_checks > self.total_checks:
            raise ValueError("passed_checks cannot exceed total_checks")
        if self.total_checks == 0:
            if self.last_eval_step is not None or self.last_eval_id is not None or self.used_seeds:
                raise ValueError("An unchecked curriculum cannot contain past evaluation state")
        elif (self.last_eval_step is None or not self.used_seeds
              or self.last_eval_id != self.used_eval_ids[-1]):
            raise ValueError("Past evaluation state is inconsistent")
        if self.stage_passed and self.passed_checks == 0:
            raise ValueError("A passed stage needs successful validation checks")
        if self.complete and not self.stage_passed:
            raise ValueError("A complete curriculum must have passed its final stage")
        if config is None:
            return
        scales = config.scales()
        if self.stage_index >= len(scales):
            raise ValueError("stage_index is outside the configured friction schedule")
        if len(self.used_seeds) != self.total_checks * config.validation_episodes:
            raise ValueError("Consumed seed count does not match this curriculum's validation batch size")
        if self.passed_checks > config.consecutive_passes:
            raise ValueError("Successful-check streak exceeds the configured requirement")
        if self.stage_passed != (self.passed_checks == config.consecutive_passes):
            raise ValueError("Passed-stage flag does not match its successful-check streak")
        if self.complete != (self.stage_passed and self.stage_index == len(scales) - 1):
            raise ValueError("Complete flag does not match the final validated stage")
        required_checks = self.stage_index * config.consecutive_passes + self.passed_checks
        if self.total_checks < required_checks:
            raise ValueError("Curriculum state lacks enough checks to have reached this stage")

    def scale(self, config: CurriculumConfig) -> float:
        self.validate(config)
        return config.scales()[self.stage_index]

    def next_evaluation_step(self, config: CurriculumConfig) -> int:
        """Earliest next check; callers should also require new gradient updates."""
        self.validate(config)
        previous = self.stage_started_step if self.last_eval_step is None else max(self.stage_started_step, self.last_eval_step)
        return max(self.stage_started_step + config.min_stage_steps, previous + config.eval_every)

    def due(self, step: int, config: CurriculumConfig) -> bool:
        step = _integer(step, "training step")
        self.validate(config)
        return bool(config.enabled and not self.stage_passed and not self.complete
                    and step >= self.next_evaluation_step(config))

    def _decision(self, config: CurriculumConfig, action: str, counted: bool,
                  passed: bool | None, reason: str) -> GateDecision:
        scales = config.scales()
        next_scale = scales[self.stage_index + 1] if action == "advance" else None
        return GateDecision(action, counted, passed, reason, scales[self.stage_index],
                            next_scale, self.passed_checks, self.total_checks)

    def _batch(self, summary: Mapping[str, Any], config: CurriculumConfig) -> tuple[tuple[int, ...], float, float]:
        if not isinstance(summary, Mapping):
            raise ValueError("validation summary must be an object")
        if summary.get("cancelled") or summary.get("interrupted") or summary.get("evaluation_complete") is False:
            raise ValueError("validation was interrupted or incomplete")
        if summary.get("deterministic") is not True:
            raise ValueError("curriculum checks must use deterministic policy actions")
        count = _integer(summary.get("episodes"), "validation episodes", 1)
        if count != config.validation_episodes:
            raise ValueError(f"expected {config.validation_episodes} complete evaluation episodes, got {count}")
        duration = _finite(summary.get("episode_seconds"), "validation episode_seconds")
        if duration < 4.0:
            raise ValueError("validation episodes must allow swing-up and a final 2-second hold (at least 4 seconds)")
        raw_seeds = summary.get("seeds")
        if isinstance(raw_seeds, (str, bytes)) or not isinstance(raw_seeds, Sequence):
            raise ValueError("validation seeds must be supplied")
        seeds = tuple(_integer(seed, "validation seed") for seed in raw_seeds)
        if len(seeds) != count or len(set(seeds)) != count:
            raise ValueError("every validation episode must have its own recorded seed")
        if set(seeds).intersection(self.used_seeds):
            raise ValueError("validation seeds were already consumed by an earlier check")
        success = _finite(summary.get("final_success_rate"), "final_success_rate")
        rails = _finite(summary.get("rail_hit_rate"), "rail_hit_rate")
        for name, rate in (("final_success_rate", success), ("rail_hit_rate", rails)):
            if not 0.0 <= rate <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
            if not math.isclose(rate * count, round(rate * count), abs_tol=1e-8, rel_tol=0.0):
                raise ValueError(f"{name} does not correspond to an integer number of episodes")
        if success + rails > 1.0 + 1e-12:
            raise ValueError("A final successful episode cannot also have a rail hit")
        return seeds, success, rails

    def observe(self, summary: Mapping[str, Any], step: int, evaluation_id: str,
                config: CurriculumConfig) -> GateDecision:
        """Record one complete independent check, or ignore an invalid attempt.

        A valid failure resets the consecutive-success streak. Cancelled,
        incomplete, duplicate, stale, too-early or malformed batches leave all
        progress unchanged, including IDs and seed reservation, so a legitimate
        retry can still use its batch. No success_rate/return heuristic can
        substitute for the measured final-success and rail criteria.
        """
        step = _integer(step, "training step")
        if not isinstance(evaluation_id, str) or not evaluation_id:
            raise ValueError("evaluation_id must be a nonempty string")
        self.validate(config)
        if not config.enabled:
            return self._decision(config, "hold", False, None, "Curriculum is disabled")
        if self.complete:
            return self._decision(config, "complete", False, None, "The full-friction stage is already validated")
        if self.stage_passed:
            return self._decision(config, "advance", False, None, "The current stage has already passed; advance before another check")
        if evaluation_id in self.used_eval_ids:
            return self._decision(config, "hold", False, None, "Validation ID was already consumed")
        if not self.due(step, config):
            return self._decision(config, "hold", False, None,
                                  f"Keep training at this stage; next independent check is due at step {self.next_evaluation_step(config)}")
        try:
            seeds, success, rails = self._batch(summary, config)
        except ValueError as error:
            return self._decision(config, "hold", False, None, f"Ignored validation: {error}")
        passed = (success + 1e-12 >= config.final_success_threshold
                  and rails <= config.rail_hit_threshold + 1e-12)
        self.total_checks += 1
        self.last_eval_step, self.last_eval_id = step, evaluation_id
        self.used_eval_ids += (evaluation_id,)
        self.used_seeds += seeds
        self.passed_checks = self.passed_checks + 1 if passed else 0
        self.stage_passed = self.passed_checks == config.consecutive_passes
        if self.stage_passed:
            self.complete = self.stage_index == len(config.scales()) - 1
            action = "complete" if self.complete else "advance"
            reason = ("Full target friction validated" if self.complete else
                      "Current friction level validated; next stage may begin")
        else:
            action = "hold"
            reason = (f"Passed {self.passed_checks}/{config.consecutive_passes} independent checks; continue training"
                      if passed else
                      f"Keep this friction level: final success {success:.1%}, rail hits {rails:.1%}; successful-check streak reset")
        self.validate(config)
        return self._decision(config, action, True, passed, reason)

    def advance(self, step: int, config: CurriculumConfig) -> float:
        """Advance one stage only after a passed gate; return its new scale."""
        step = _integer(step, "training step")
        self.validate(config)
        if not config.enabled or not self.stage_passed or self.complete:
            raise RuntimeError("Friction can increase only after a passed nonfinal curriculum stage")
        if step < self.stage_started_step or (self.last_eval_step is not None and step < self.last_eval_step):
            raise ValueError("Stage advancement cannot move the training clock backwards")
        self.stage_index += 1
        self.stage_started_step = step
        self.passed_checks = 0
        self.stage_passed = False
        self.validate(config)
        return self.scale(config)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        values = asdict(self)
        values["used_eval_ids"] = list(self.used_eval_ids)
        values["used_seeds"] = list(self.used_seeds)
        return {"schema_version": 1, **values}

    @classmethod
    def from_dict(cls, values: Mapping[str, Any], config: CurriculumConfig | None = None) -> "CurriculumState":
        if not isinstance(values, Mapping):
            raise ValueError("curriculum state must be a JSON object")
        values = dict(values)
        version = values.pop("schema_version", 1)
        if isinstance(version, bool) or version != 1:
            raise ValueError("Unsupported curriculum-state schema_version")
        try:
            state = cls(**values)
        except TypeError as error:
            raise ValueError(f"Invalid curriculum state: {error}") from error
        state.validate(config)
        return state
