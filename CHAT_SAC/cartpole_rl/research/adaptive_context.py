"""Frozen adaptive task identities shared by learner, evaluator and viewer."""
from __future__ import annotations

from ..simulators.registry import simulator_to_dict

from dataclasses import asdict, replace
import hashlib
import json


def adaptive_fingerprint(config):
    """Physical task + controller identity, independent of live reward/optimizer edits."""
    if not config.adaptive_curriculum:
        raise ValueError("An adaptive configuration is required")
    schedule = config.learning_schedule
    stage = schedule.resolve_adaptive(config, allowed=True)
    adaptive = schedule.adaptive.to_dict()
    # Reward edits cannot change the physical pass/fail task or its seed sets.
    adaptive.get("fixed", {}).pop("reward", None)
    identity = {"adaptive": adaptive, "simulator": simulator_to_dict(stage.simulator),
                "environment": asdict(stage.environment),
                "randomization": stage.to_dict()["randomization"],
                "algorithm": config.algorithm,
                "multiobjective": config.multiobjective.to_dict() if config.constrained_multiobjective else None}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


_SNAPSHOT_FIELDS = {"schema_version", "range_version", "config_fingerprint", "active_parameter", "bounds"}
_PHASED_SNAPSHOT_FIELDS = _SNAPSHOT_FIELDS | {"phase_index", "phase_name"}


def initial_range_snapshot(config):
    adaptive = config.learning_schedule.adaptive
    if adaptive.phased:
        first = adaptive.phases[0]
        return {"schema_version": 2, "range_version": 0, "config_fingerprint": adaptive_fingerprint(config),
                "phase_index": 0, "phase_name": first.name, "active_parameter": first.parameter,
                "bounds": {name: list(spec.initial_range) for name, spec in adaptive.parameters.items()}}
    spec = adaptive.parameter
    return {"schema_version": 1, "range_version": 0,
            "config_fingerprint": adaptive_fingerprint(config), "active_parameter": spec.name,
            "bounds": {spec.name: list(spec.initial_range)}}


def validate_range_snapshot(config, snapshot=None):
    snapshot = initial_range_snapshot(config) if snapshot is None else snapshot
    adaptive = config.learning_schedule.adaptive
    expected_fields, schema = (_PHASED_SNAPSHOT_FIELDS, 2) if adaptive.phased else (_SNAPSHOT_FIELDS, 1)
    if not isinstance(snapshot, dict) or set(snapshot) != expected_fields:
        raise ValueError("Invalid adaptive range snapshot fields")
    if (isinstance(snapshot["schema_version"], bool) or snapshot["schema_version"] != schema or
            isinstance(snapshot["range_version"], bool) or
            not isinstance(snapshot["range_version"], int) or not 0 <= snapshot["range_version"] < 2**63 or
            snapshot["config_fingerprint"] != adaptive_fingerprint(config)):
        raise ValueError("Adaptive range snapshot identity differs from this task")
    if adaptive.phased:
        index = snapshot["phase_index"]
        if (isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(adaptive.phases) or
                snapshot["phase_name"] != adaptive.phases[index].name or
                snapshot["active_parameter"] != adaptive.phases[index].parameter):
            raise ValueError("Adaptive range snapshot phase differs from this task")
        config.learning_schedule.resolve_adaptive(config, snapshot["bounds"], phase=index)
    else:
        if snapshot["active_parameter"] != adaptive.parameter.name:
            raise ValueError("Adaptive range snapshot identity differs from this task")
        config.learning_schedule.resolve_adaptive(config, snapshot["bounds"])
    return json.loads(json.dumps(snapshot, allow_nan=False))


def metadata_range(config, metadata):
    if not config.adaptive_curriculum:
        return None
    direct = metadata.get("adaptive_range")
    nested = metadata.get("active_dynamics", {}).get("adaptive_range")
    if direct is None and nested is None and metadata:
        raise ValueError("Adaptive actor metadata is missing its saved range snapshot; cannot assume the initial range")
    if direct is not None and nested is not None and direct != nested:
        raise ValueError("Actor adaptive range disagrees with active dynamics")
    return validate_range_snapshot(config, direct if direct is not None else nested)


def frozen_adaptive_benchmark(config, randomization):
    """One fixed condition, explicitly labelled as a benchmark by its caller.

    Recordings and returns use the actor's active reward (``config.reward``,
    including live edits and phase rewards), so replays show the reward the
    policy was trained on. Pass/fail and the benchmark fingerprint are
    physical and do not depend on the reward.
    """
    from .learning_schedule import LearningScheduleConfig, StageDefinition
    from .restart_config import StateRestartConfig
    stage = config.learning_schedule.resolve_adaptive(config)
    mapping = {**stage.to_dict()["randomization"], **randomization}
    schedule = LearningScheduleConfig(enabled=True, stages=(StageDefinition(
        name="Frozen adaptive benchmark", randomization=mapping),))
    return replace(config, simulator=stage.simulator, environment=stage.environment, reward=config.reward,
                   curriculum=replace(config.curriculum, enabled=False),
                   staged_curriculum=replace(config.staged_curriculum, enabled=False),
                   learning_schedule=schedule,
                   evaluation=replace(config.evaluation, auto_start=False),
                   state_restarts=StateRestartConfig()).validate()


def allowed_bounds(config):
    """Full allowed range of every adaptive parameter (the fixed benchmark task)."""
    return {name: list(spec.allowed_range)
            for name, spec in config.learning_schedule.adaptive.parameters.items()}


def benchmark_fingerprint(config):
    rules = config.learning_schedule.adaptive.evaluation
    value = {"task": adaptive_fingerprint(config), "bounds": allowed_bounds(config),
             "seeds": rules.seed_sets()["benchmark"], "selection": "physical_lexicographic_v1"}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


__all__ = ["adaptive_fingerprint", "initial_range_snapshot", "validate_range_snapshot",
           "metadata_range", "frozen_adaptive_benchmark", "allowed_bounds", "benchmark_fingerprint"]
