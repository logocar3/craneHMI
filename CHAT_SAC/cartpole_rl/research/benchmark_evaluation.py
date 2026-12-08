"""Evaluate immutable actors on an explicit fixed task, independent of training.

The cloned artifact has a new, clearly labelled identity and identical weights.
It cannot be mistaken for the source actor's curriculum qualification result.
Both source and benchmark checksums remain in every summary.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .checkpoints import load_actor_payload, publish_actor_snapshot, write_json_atomic
from .config import ResearchConfig, config_hash
from .environment_factory import active_environment, environment_settings, stage_context
from .restart_config import StateRestartConfig


def fixed_benchmark_config(config: ResearchConfig) -> ResearchConfig:
    """Freeze the authored top-level physical target and success definition.

    This convenience function does not guess a stage's target or change the
    user's reward. An explicitly authored benchmark YAML is preferred when a
    schedule changes top-level conditions or success goals.
    """
    return replace(config,
        curriculum=replace(config.curriculum, enabled=False),
        staged_curriculum=replace(config.staged_curriculum, enabled=False),
        learning_schedule=replace(config.learning_schedule, enabled=False),
        evaluation=replace(config.evaluation, auto_start=False),
        state_restarts=StateRestartConfig()).validate()


def validate_benchmark_config(benchmark):
    benchmark.validate()
    if benchmark.curriculum.enabled or benchmark.staged_curriculum.enabled:
        raise ValueError("A fixed benchmark must disable curriculum and staged_curriculum")
    schedule = benchmark.learning_schedule
    if schedule.enabled:
        if getattr(schedule, "mode", "stages") != "stages" or len(schedule.stages) != 1:
            raise ValueError("A benchmark may use only one frozen non-adaptive stage, with no changing distribution")
        if benchmark.resolved_stages[0].reward.digest != benchmark.reward.digest:
            raise ValueError("Put the fixed benchmark reward at top level; its one stage must use the same reward")
    environment = environment_settings(benchmark)
    if environment.success_hold_seconds > environment.episode_seconds:
        raise ValueError("Benchmark success window must fit inside its episode")
    return benchmark


def validate_benchmark_compatibility(source, benchmark, *, source_metadata=None, actor_spec=None):
    """Check tensor layout and the physical meaning of its sample/clock axes.

    Actor frames are (x/rail_limit, sin(angle), cos(angle), normalized_command).
    Rail limits, force/volt limits and noise may differ deliberately in a target
    benchmark; these dimensionless channels keep the same semantics. History
    length, sampling period and optional normalized episode clock may not drift.
    """
    validate_benchmark_config(benchmark)
    if source.algorithm != benchmark.algorithm:
        raise ValueError("Benchmark algorithm must match the source actor's architecture")
    source_env = environment_settings(source, snapshot_metadata=source_metadata)
    target_env = environment_settings(benchmark)
    for name in ("history_length", "history_stride", "recent_action_steps", "include_time", "task", "reward_inputs"):
        if getattr(source_env, name) != getattr(target_env, name):
            raise ValueError(f"Fixed benchmark changes actor observation layout: {name}")
    source_sim, _ = active_environment(source, snapshot_metadata=source_metadata)
    target_sim, _ = active_environment(benchmark)
    if source_sim.control_dt != target_sim.control_dt:
        raise ValueError("Fixed benchmark changes actor history sample time (control_dt)")
    if source_env.include_time and source_env.episode_seconds != target_env.episode_seconds:
        raise ValueError("Fixed benchmark changes normalized episode clock semantics; keep episode_seconds identical")
    if actor_spec is not None and actor_spec.get("observation_dim") != benchmark.observation_dim:
        raise ValueError("Fixed benchmark observation dimensions do not match the frozen actor")
    return benchmark


def evaluate_fixed_benchmark(source_snapshot, benchmark_config, output_dir, *, seeds,
                             device="cpu", record_episodes=0, stop_requested=None,
                             purpose="fixed_benchmark"):
    """Return the standard evaluation result, with explicit benchmark provenance.

    No live learner objects, optimizer state, global policy selection or replay
    buffers are touched. The source is resolved once to an immutable snapshot.
    """
    from .evaluator import evaluate_snapshot

    if purpose not in ("fixed_benchmark", "hpo_tuning", "hpo_confirmation", "adr_benchmark"):
        raise ValueError("Unsupported fixed benchmark purpose")
    payload, source_info, source_config = load_actor_payload(source_snapshot, device="cpu")
    benchmark = validate_benchmark_compatibility(source_config, benchmark_config,
        source_metadata=source_info, actor_spec=payload["actor_spec"])
    output = Path(output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a new fixed benchmark directory to preserve previous evidence")
    output.mkdir(parents=True, exist_ok=True)
    provenance = {
        "purpose": purpose, "gate_eligible": False,
        "source_checkpoint_id": source_info["checkpoint_id"],
        "source_snapshot_path": source_info["checkpoint_path"],
        "source_snapshot_sha256": source_info["sha256"],
        "source_config_hash": source_info["config_hash"],
        "source_run_id": source_info.get("run_id"),
        "source_transitions": source_info.get("transitions", 0),
        "source_reward_hash": source_config.reward.digest,
        "source_active_dynamics": source_info.get("active_dynamics"),
        "benchmark_config_hash": config_hash(benchmark),
        "benchmark_reward_hash": benchmark.reward.digest,
        "observation_semantics": "measured_x/rail_limit,sin(angle),cos(angle),normalized_command_history",
        # Source provenance; the benchmark itself always starts episodes normally.
        "training_uses_state_restarts": source_config.state_restarts.enabled,
    }
    context = stage_context(benchmark, 0)
    metadata = {
        **provenance, "run_id": source_info.get("run_id"),
        "transitions": source_info.get("transitions", 0),
        "gradient_updates": source_info.get("gradient_updates", 0),
        "actor_updates": source_info.get("actor_updates", 0),
        "algorithm": source_config.algorithm, "stage_index": 0,
        "friction_scale": (1.0 if benchmark.learning_schedule.enabled else context["friction_range"][1]),
        "active_dynamics": context,
        "reward_revision": benchmark.reward.revision, "reward_hash": benchmark.reward.digest,
    }
    clone = publish_actor_snapshot(output / "frozen_actor", payload["actor_state_dict"],
                                   payload["actor_spec"], benchmark, metadata)
    manifest = {"schema_version": 1, **provenance, "benchmark_config": benchmark.to_dict(),
                "seeds": list(seeds), "actor_clone": clone}
    write_json_atomic(output / "benchmark.json", manifest)
    result = evaluate_snapshot(clone["checkpoint_path"], output / "evaluation", seeds=list(seeds),
                               device=device, record_episodes=record_episodes,
                               stop_requested=stop_requested)
    result["summary"].update(provenance)
    result["benchmark"] = manifest
    result["output_dir"] = str(output)
    # The inner evaluation retains the same explicit provenance, including
    # when a user opens its ordinary replay/summary folder directly.
    write_json_atomic(output / "evaluation" / "summary.json", result)
    write_json_atomic(output / "summary.json", result)
    return result


__all__ = ["fixed_benchmark_config", "validate_benchmark_config",
           "validate_benchmark_compatibility", "evaluate_fixed_benchmark"]
