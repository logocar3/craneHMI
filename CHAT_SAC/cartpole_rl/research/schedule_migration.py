"""Explicit legacy-plan conversion for a new experiment, never checkpoint resume.

Old saved runs keep their original scheduler and configuration identity.
This opt-in helper makes the old conditions visible as editable YAML entries.
"""
from __future__ import annotations

from dataclasses import fields, replace

from .config import ResearchConfig
from ..simulators.registry import simulator_to_dict
from .environment_factory import active_environment, stage_context
from .learning_schedule import LearningScheduleConfig, StageGateConfig


def _gate_values(config, source):
    result = StageGateConfig().to_dict()
    for item in fields(StageGateConfig):
        if hasattr(source, item.name):
            result[item.name] = getattr(source, item.name)
    result["validation_episodes"] = config.evaluation.episodes
    return result


def convert_legacy_schedule(config: ResearchConfig) -> ResearchConfig:
    """Return an equivalent explicit condition sequence for a NEW run.

    The source object is unchanged. Conversion does not read or rewrite actor
    files, checkpoints, progress, replay or the original run directory. Existing
    explicit schedules are returned unchanged; disabled explicit drafts must
    be enabled/edited rather than overwritten by legacy conversion.
    """
    if not isinstance(config, ResearchConfig):
        raise TypeError("config must be a ResearchConfig")
    config.validate()
    if config.learning_schedule.enabled:
        return config
    if config.learning_schedule != LearningScheduleConfig():
        raise ValueError("This configuration already contains an explicit schedule draft; edit or enable it instead of converting legacy stages")

    staged = config.staged_curriculum.enabled
    friction = config.curriculum.enabled
    source = config.staged_curriculum if staged else config.curriculum
    count = len(source.scales()) if staged or friction else 1
    entries = []
    for index in range(count):
        context = stage_context(config, index)
        simulator, extra = active_environment(config, index)
        base = simulator_to_dict(config.simulator)
        changed = {name: value for name, value in simulator_to_dict(simulator).items()
                   if value != base.get(name)}
        entry = {"name": context["name"], "simulator": changed}
        if staged:
            low, high = extra["friction_scale_range"]
            entry["randomization"] = {"friction_scale": {"uniform": [low, high]}}
            # Previously generated reward terms are now ordinary editable text.
            entry["reward"] = config.staged_curriculum.reward_for_stage(
                index, config.simulator, config.environment.operating_clearance,
                revision=config.reward.revision).to_dict()
        entries.append(entry)

    defaults = {"gate": _gate_values(config, source), "reward": config.reward.to_dict()}
    if not (staged or friction):
        defaults["gate"]["eval_every"] = config.training.snapshot_every
    schedule = LearningScheduleConfig.from_dict({
        "enabled": True,
        "continue_after_complete": config.staged_curriculum.continue_after_complete if staged else True,
        "defaults": defaults, "stages": entries,
    })
    return replace(config,
        curriculum=replace(config.curriculum, enabled=False),
        staged_curriculum=replace(config.staged_curriculum, enabled=False),
        learning_schedule=schedule).validate()


__all__ = ["convert_legacy_schedule"]
