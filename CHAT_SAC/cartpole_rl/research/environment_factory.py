"""One reconstruction path for training, evaluation and policy simulation.

Explicit schedules resolve complete stage constants and episode distributions.
Older staged runs keep target friction in ``SimulatorConfig`` and pass a
multiplier range separately; legacy snapshots retain their scalar behavior.
Saved dynamics are checked against immutable configuration before a standalone
test override is applied.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from numbers import Integral, Real
from typing import Mapping

from ..simulators.registry import scale_friction, simulator_to_dict
from .config import ResearchConfig
from .domain_randomization import parameter_bounds


def _index(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("stage index must be a nonnegative integer")
    return int(value)


def _scale(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("friction scale must be a finite number in [0, 1]")
    return float(value)


def _override_scale(value):
    """Explicit test friction: any nonnegative fraction of target (above 1 = more friction than target)."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError("test friction scale must be a finite nonnegative number")
    return float(value)


def stage_context(config: ResearchConfig, stage_index=0, *, adaptive_snapshot=None):
    """Return the exact JSON-safe stage identity for actor/request metadata."""
    if not isinstance(config, ResearchConfig):
        raise TypeError("config must be a ResearchConfig")
    index = _index(stage_index)
    if config.learning_schedule.enabled:
        stage = config.resolved_stages[index] if index < len(config.resolved_stages) else None
        if stage is None:
            raise ValueError("stage index is outside learning_schedule.stages")
        if config.adaptive_curriculum:
            from .adaptive_context import validate_range_snapshot
            adaptive_snapshot = validate_range_snapshot(config, adaptive_snapshot)
            stage = config.learning_schedule.resolve_adaptive(
                config, adaptive_snapshot["bounds"], **({"phase": adaptive_snapshot["phase_index"]}
                                                         if "phase_index" in adaptive_snapshot else {}))
        sim, env = stage.simulator, _objective_environment(config, stage.environment)
        environment = stage.to_dict()["environment"]
        if config.constrained_multiobjective:
            environment = {**environment, "success_angle_deg": env.success_angle_deg,
                           "success_cart_position": env.success_cart_position,
                           "success_hold_seconds": env.success_hold_seconds}
        randomization = stage.to_dict()["randomization"]
        delay = (parameter_bounds(sim, randomization, "input_delay_samples")
                 if "input_delay_samples" in randomization else
                 sim.input_delay_range or (sim.input_delay_samples, sim.input_delay_samples))
        result = {"schema_version": 1, "mode": "schedule", "index": index,
                "name": stage.name, "phase": "custom", "delay_range": list(delay),
                "friction_range": list(parameter_bounds(sim, randomization, "friction_scale")),
                "penalty_fraction": 0.0, "simulator": simulator_to_dict(sim),
                "environment": environment,
                "randomization": randomization, "gate": stage.gate.to_dict(),
                "configured_reward": stage.reward.to_dict(),
                "operating_clearance": env.operating_clearance,
                "operating_limit": env.operating_limit(sim)}
        if config.adaptive_curriculum:
            result.update(mode="adaptive", phase="adaptive", adaptive_range=adaptive_snapshot)
        return result
    if config.staged_curriculum.enabled:
        profile = config.staged_curriculum.stage(index).to_dict()
        mode = "staged"
    else:
        scales = config.curriculum.scales()
        if config.curriculum.enabled and index >= len(scales):
            raise ValueError("stage index is outside the configured friction curriculum")
        scale = scales[index] if config.curriculum.enabled else 1.0
        delay_range = config.simulator.input_delay_range or (
            config.simulator.input_delay_samples, config.simulator.input_delay_samples)
        profile = {"index": index,
                   "name": f"Friction {scale:.0%} of target" if config.curriculum.enabled else "Fixed configured plant",
                   "phase": "friction" if config.curriculum.enabled else "fixed",
                   "delay_range": list(delay_range), "friction_range": [scale, scale],
                   "penalty_fraction": 0.0}
        mode = "legacy"
    return {"schema_version": 1, "mode": mode, **profile,
            "operating_clearance": config.environment.operating_clearance,
            "operating_limit": config.environment.operating_limit(config.simulator)}


def _objective_environment(config, environment):
    return config.effective_environment(environment)


def environment_settings(config: ResearchConfig, stage_index=0, *, snapshot_metadata=None):
    """Resolve duration, success criteria and limits from the same saved stage."""
    metadata = {} if snapshot_metadata is None else snapshot_metadata
    index = _index(metadata.get("stage_index", stage_index))
    if config.learning_schedule.enabled:
        if index >= len(config.resolved_stages):
            raise ValueError("stage index is outside learning_schedule.stages")
        return _objective_environment(config, config.resolved_stages[index].environment)
    return _objective_environment(config, config.environment)


def active_environment(config: ResearchConfig, stage_index=0, *,
                       snapshot_metadata: Mapping | None = None, friction_override=None):
    """Return ``(SimulatorConfig, extra_env_kwargs)`` for one active stage.

    A supplied snapshot's stage index takes precedence over the fallback
    ``stage_index``. Extras carry the episode randomization map and/or legacy
    friction range; resolve duration and success rules with environment_settings.
    A standalone friction override changes only friction, retaining every other
    saved distribution and operating boundary.
    """
    if snapshot_metadata is not None and not isinstance(snapshot_metadata, Mapping):
        raise TypeError("snapshot_metadata must be a mapping")
    metadata = {} if snapshot_metadata is None else snapshot_metadata
    index = _index(metadata.get("stage_index", stage_index))
    from .adaptive_context import metadata_range
    adaptive_snapshot = metadata_range(config, metadata)
    context = stage_context(config, index, adaptive_snapshot=adaptive_snapshot)
    if "active_dynamics" in metadata:
        try:
            saved = json.dumps(metadata["active_dynamics"], sort_keys=True, separators=(",", ":"), allow_nan=False)
            expected = json.dumps(context, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid actor active_dynamics metadata") from error
        if saved != expected:
            raise ValueError("Actor active_dynamics differs from its saved stage/configuration")
    override = None if friction_override is None else _override_scale(friction_override)
    if config.learning_schedule.enabled:
        stage = config.resolved_stages[index]
        if config.adaptive_curriculum:
            stage = config.learning_schedule.resolve_adaptive(
                config, adaptive_snapshot["bounds"], **({"phase": adaptive_snapshot["phase_index"]}
                                                         if "phase_index" in adaptive_snapshot else {}))
        if "friction_scale" in metadata and _scale(metadata["friction_scale"]) != 1.0:
            raise ValueError("An explicit schedule actor uses its full saved stage, not a legacy scalar stage")
        randomization = stage.to_dict()["randomization"]
        extras = {}
        if override is not None:
            randomization.pop("friction_scale", None)
            extras["friction_scale_range"] = (override, override)
        if randomization:
            extras["parameter_randomization"] = randomization
        if config.adaptive_curriculum and override is None:
            extras.update(adaptive_allowed_randomization=config.learning_schedule.adaptive.allowed_randomization(),
                          range_version=adaptive_snapshot["range_version"])
        return stage.simulator, extras
    if config.staged_curriculum.enabled:
        stage = config.staged_curriculum.stage(index)
        if "friction_scale" in metadata and _scale(metadata["friction_scale"]) != stage.friction_range[1]:
            raise ValueError("Actor friction scale differs from its saved staged curriculum")
        low, high = stage.delay_range
        simulator = replace(config.simulator, input_delay_samples=high,
                            input_delay_range=None if low == high else (low, high))
        friction = stage.friction_range if override is None else (override, override)
        return simulator, {"friction_scale_range": friction}
    fraction = _scale(metadata.get("friction_scale", context["friction_range"][1]))
    if "active_dynamics" in metadata and fraction != context["friction_range"][1]:
        raise ValueError("Actor friction scale differs from its active_dynamics metadata")
    return scale_friction(config.simulator, fraction if override is None else override), {}
