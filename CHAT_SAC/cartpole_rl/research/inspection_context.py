"""Read-only stage and recorded-episode settings for policy/reward previews."""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Mapping

from ..physics import SimulatorConfig
from ..simulators.registry import backend_for, simulator_from_dict
from .domain_randomization import parameter_bounds
from .environment_factory import active_environment, environment_settings, stage_context


@dataclass(frozen=True)
class InspectionContext:
    simulator: SimulatorConfig
    environment: object
    stage: dict
    source: str
    label: str


def _equal(first, second):
    if isinstance(first, Real) and isinstance(second, Real):
        return math.isclose(first, second, rel_tol=1e-6, abs_tol=1e-12)
    return first == second


def inspection_context(config, *, stage_index=0, snapshot_metadata=None, replay_metadata=None):
    """Resolve nominal stage settings, or validate and use a recorded draw.

    A policy slice never samples a new plant. It either declares the resolved
    fixed values, or uses the actual plant belonging to its held history.
    """
    metadata = {} if snapshot_metadata is None else snapshot_metadata
    index = metadata.get("stage_index", stage_index)
    simulator, _ = active_environment(config, index, snapshot_metadata=snapshot_metadata)
    environment = environment_settings(config, index, snapshot_metadata=snapshot_metadata)
    from .adaptive_context import metadata_range
    stage = stage_context(config, index, adaptive_snapshot=metadata_range(config, metadata))
    if replay_metadata is None:
        label = f"Nominal values for stage {index + 1}: {stage['name']}."
        if stage.get("randomization"):
            label += " Per-episode parameter draws can differ."
        return InspectionContext(simulator, environment, stage, "nominal_stage", label)
    if not isinstance(replay_metadata, Mapping):
        raise ValueError("Recorded history requires its replay metadata")
    saved_environment = replay_metadata.get("environment", {})
    if not isinstance(saved_environment, Mapping) or any(
            saved_environment.get(key) != getattr(environment, key)
            for key in ("history_length", "history_stride", "recent_action_steps")):
        raise ValueError("Replay history encoding differs from this actor; choose a matching replay")
    stored = replay_metadata.get("simulator")
    if not isinstance(stored, Mapping):
        raise ValueError("Replay measurement encoding has no recorded simulator parameters")
    sampled = simulator_from_dict(stored)
    randomization = stage.get("randomization", {})
    if config.learning_schedule.enabled:
        saved_stage = replay_metadata.get("policy_active_dynamics", replay_metadata.get("active_dynamics"))
        if saved_stage != stage:
            raise ValueError("Replay stage differs from this actor; choose a replay of the same configured stage")
        dynamics = replay_metadata.get("episode_dynamics", {})
        recorded = dynamics.get("simulator_parameters") if isinstance(dynamics, Mapping) else None
        if recorded is not None and simulator_from_dict(recorded) != sampled:
            raise ValueError("Replay simulator parameters disagree with its recorded episode")
    else:
        # Older recordings lack explicit stages and sampled-parameter records.
        # Preserve their stricter encoding comparison before accepting history.
        for name in ("position_limit", "x_quantum", "angle_bins", "force_limit", "force_per_volt"):
            if not _equal(getattr(sampled, name), getattr(simulator, name)):
                raise ValueError("Replay measurement encoding differs from this actor; choose a matching replay")
        return InspectionContext(sampled, environment, stage, "recorded_episode",
                                 "Recorded episode values; older history and action scaling match this actor.")
    for name, fixed in backend_for(simulator).config_to_dict(simulator).items():
        actual = getattr(sampled, name)
        if name == "input_delay_range":
            if actual is not None and actual != simulator.input_delay_range:
                raise ValueError("Replay delay distribution differs from its configured stage")
            continue
        if name in randomization:
            low, high = parameter_bounds(simulator, randomization, name)
        elif name == "input_delay_samples" and simulator.input_delay_range is not None:
            low, high = simulator.input_delay_range
        else:
            if not _equal(actual, fixed):
                raise ValueError(f"Replay simulator {name} differs from its configured stage/encoding")
            continue
        tolerance = 1e-6 * max(abs(low), abs(high), 1e-12)
        if actual < low - tolerance or actual > high + tolerance:
            raise ValueError(f"Replay simulator {name} lies outside its configured episode range")
    return InspectionContext(sampled, environment, stage, "recorded_episode",
                             f"Recorded episode values for stage {index + 1}: {stage['name']}; using its sampled plant and encoding.")
