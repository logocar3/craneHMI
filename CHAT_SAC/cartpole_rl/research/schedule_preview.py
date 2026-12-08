"""Read-only schedule inspection shared by the GUI and command-line preview.

This module resolves exactly the same stage objects as the learner. It does
not create an environment, load an actor, or start a training process.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .config import ResearchConfig, load_config
from ..simulators.registry import simulator_to_dict
from .config_io import parse_config_text


def preview_config(config: ResearchConfig) -> dict:
    """Validate all stages and return the effective, serializable conditions."""
    config.validate()
    schedule = config.learning_schedule
    adaptive = None
    if schedule.is_adaptive:
        stages = [schedule.resolve_adaptive(config).to_dict()]
        adaptive = schedule.adaptive.to_dict()
        mode = "adaptive"
    elif schedule.enabled:
        stages = [schedule.resolve(config, index).to_dict()
                  for index in range(len(schedule.stages))]
        mode = "learning_schedule"
    else:
        # Older experiments remain inspectable without silently converting
        # their checkpoint/configuration identity into the new schema.
        from .environment_factory import active_environment, stage_context
        count = (len(config.staged_curriculum.stages()) if config.staged_curriculum.enabled
                 else len(config.curriculum.scales()) if config.curriculum.enabled else 1)
        stages = []
        for index in range(count):
            simulator, extra = active_environment(config, index)
            context = stage_context(config, index)
            reward = (config.staged_curriculum.reward_for_stage(index, config.simulator,
                      config.environment.operating_clearance)
                      if config.staged_curriculum.enabled else config.reward)
            stages.append({"index": index, "name": context["name"],
                "simulator": simulator_to_dict(simulator), "environment": asdict(config.environment),
                "reward": asdict(reward), "gate": asdict(config.gate_config),
                "randomization": ({"friction_scale": {"uniform": list(extra["friction_scale_range"])}}
                                  if "friction_scale_range" in extra else {}),
                "legacy_context": context})
        mode = "legacy_staged" if config.staged_curriculum.enabled else "legacy_friction" if config.curriculum.enabled else "fixed"
    return {
        "schema_version": 1,
        "mode": mode,
        "stage_count": len(stages),
        "total_transitions": config.training.total_transitions,
        "num_envs": config.training.num_envs,
        "observation_dim": config.observation_dim,
        "composition": ("Global configuration, then schedule defaults, then adaptive.fixed, then the active range. "
                        "The range changes only for future episode resets."
                        if adaptive is not None else
                        "Global configuration, then schedule defaults, then this stage. No previous-stage inheritance."),
        "base_simulator": simulator_to_dict(config.simulator),
        "stages": stages,
        **({"adaptive": adaptive} if adaptive is not None else {}),
    }


def preview_text(text: str, *, format: str = "yaml") -> tuple[ResearchConfig, dict]:
    config = ResearchConfig.from_dict(parse_config_text(text, format=format))
    return config, preview_config(config)


def _value(value):
    if isinstance(value, float):
        return f"{value:.7g}"
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def stage_overview(stage: dict, base_simulator: dict) -> tuple[str, str, str]:
    """Concise labels; the detail pane retains every resolved property."""
    changes = [f"{key}={_value(value)}" for key, value in stage["simulator"].items()
               if value != base_simulator.get(key)]
    randomized = []
    for key, value in stage.get("randomization", {}).items():
        unit = value.get("unit") if isinstance(value, dict) else None
        if isinstance(value, dict) and unit is not None:
            value = {name: item for name, item in value.items() if name != "unit"}
        if isinstance(value, dict) and len(value) == 1:
            kind, bounds = next(iter(value.items()))
            if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                suffix = " integers" if kind == "integer" else (" N" if unit == "newton" else "")
                randomized.append(f"{key}={_value(bounds[0])}–{_value(bounds[1])}{suffix}")
                continue
        randomized.append(f"{key}: {_value(value)}")
    conditions = "; ".join(changes + ["episode " + entry for entry in randomized]) or "Global simulator values"
    gate = stage.get("gate", {})
    if gate.get("enabled", True):
        success = gate.get("final_success_threshold", 0)
        boundary = gate.get("rail_hit_threshold", 0)
        advance = (f"≥{100 * success:g}% success; ≤{100 * boundary:g}% boundary failures; "
                   f"{gate.get('consecutive_passes', 1)} passing batches; "
                   f"{gate.get('validation_episodes', 0)} episodes/batch; "
                   f"min {gate.get('min_stage_steps', 0):,} transitions")
    else:
        advance = "Fixed environment; no automatic advancement"
    return str(stage["name"]), conditions, advance


def format_preview(report: dict) -> str:
    lines = [f"VALID · {report['stage_count']} stage(s) · {report['total_transitions']:,} aggregate transitions",
             f"Mode: {report['mode']} · {report['num_envs']} parallel environments · observation size {report['observation_dim']}",
             report["composition"], ""]
    if report["mode"] == "adaptive":
        adaptive = report["adaptive"]
        evaluation = adaptive["evaluation"]
        if adaptive.get("phases"):
            lines.append(f"Phases (each ends after {evaluation['passes_to_increase']} consecutive passing tests "
                         "at its target):")
            for number, phase in enumerate(adaptive["phases"], 1):
                name = phase.get("parameter")
                if name is None:
                    detail = "hold the current condition until passing"
                else:
                    spec = adaptive["parameters"][name]
                    both = spec.get("movable_boundary") == "both"
                    detail = (f"adapt {name} from {spec['initial_range']} to {spec['allowed_range']}, "
                              f"{'both bounds' if both else 'upper bound'} ±{spec['increase_step']:g} per expansion, "
                              f"−{spec['decrease_step']:g} after {evaluation['failures_to_decrease']} failing tests")
                reward = phase.get("reward")
                lines.append(f"   {number}. {phase['name']}: {detail}"
                             + (f"; reward = {reward['expression']}" if reward else ""))
        for name, spec in ([] if adaptive.get("phases") else list(adaptive["parameters"].items())[:1]):
            lines.extend((f"Adaptive parameter: {name} · initial {spec['initial_range']} · allowed {spec['allowed_range']}",
                f"Upper boundary: +{spec['increase_step']:g} after {evaluation['passes_to_increase']} passing tests; "
                f"−{spec['decrease_step']:g} after {evaluation['failures_to_decrease']} failing tests."))
        lines.extend((
            f"Separate distribution/frontier batches: {evaluation['distribution_episodes']}/{evaluation['frontier_episodes']} episodes; "
            f"fixed benchmark: {evaluation['benchmark_episodes']} episodes.",
            f"Cooldown: {evaluation['cooldown_evaluations']} tests; new experience: "
            f"{evaluation['min_transitions_after_change']:,} transitions after each change.", ""))
    for index, stage in enumerate(report["stages"], 1):
        name, conditions, advance = stage_overview(stage, report["base_simulator"])
        if report["mode"] == "adaptive":
            lines.extend(("Resolved initial adaptive condition", f"   {conditions}",
                          "   Range gates are defined in adaptive.evaluation, not fixed stage gates.", ""))
        else:
            lines.extend((f"{index}. {name}", f"   {conditions}", f"   {advance}", ""))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate a research configuration and inspect every effective learning stage without starting training.")
    parser.add_argument("--config", type=Path, help="Research YAML or JSON configuration")
    parser.add_argument("--fields", action="store_true", help="List every simulator property with its base default")
    parser.add_argument("--json", action="store_true", help="Print every resolved stage as JSON")
    parser.add_argument("--stage", type=int, help="Print one complete stage; numbering begins at 1")
    parser.add_argument("--convert", type=Path, help="Convert older curriculum settings into explicit stages and save a NEW YAML/JSON configuration for a new experiment")
    args = parser.parse_args(argv)
    if args.fields:
        from ..physics import SimulatorConfig
        print(json.dumps(SimulatorConfig().to_dict(), indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    if args.config is None:
        parser.error("--config is required unless --fields is used")
    try:
        config = load_config(args.config)
        if args.convert is not None:
            from .schedule_migration import convert_legacy_schedule
            import yaml
            config = convert_legacy_schedule(config)
            if args.convert.suffix.lower() not in (".yaml", ".yml", ".json"):
                raise ValueError("--convert must name a new .yaml, .yml or .json file")
            output = (json.dumps(config.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
                      if args.convert.suffix.lower() == ".json" else
                      yaml.safe_dump(config.to_dict(), sort_keys=False, allow_unicode=True))
            with args.convert.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(output)
        report = preview_config(config)
        if args.stage is not None:
            if not 1 <= args.stage <= report["stage_count"]:
                raise ValueError(f"--stage must be between 1 and {report['stage_count']}")
            selected = report["stages"][args.stage - 1]
            print(json.dumps(selected, indent=2, ensure_ascii=False, allow_nan=False))
        elif args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(format_preview(report))
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"Configuration is invalid: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
