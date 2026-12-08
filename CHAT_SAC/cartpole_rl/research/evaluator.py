"""Independent deterministic evaluation and complete episode recording.

The evaluator loads immutable actor snapshots. Its GPU/CPU rollouts, recording,
and metrics do not share an environment, actor object, or replay with training.
A gate result identifies the exact snapshot that was tested; standalone
friction sweeps never qualify a curriculum stage.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import numpy as np
import torch

from .evaluation_origins import evaluation_start_fields
from .checkpoints import load_actor_snapshot, read_json, write_json_atomic
from .batched_physics import RNG_VERSION
from .config import resolve_device
from ..simulators.registry import simulator_to_dict, simulator_version
from .environment_factory import active_environment, environment_settings, stage_context
from .replay import save_episode
from .rewards import REWARD_ENGINE_VERSION
from .algorithms import actor_action
from .torchrl_env import TorchRLCartPoleEnv


class EvaluationCancelled(Exception):
    pass


def _representative_indices(rows, maximum):
    """Keep successes, failures, a short failure, and the longest balance."""
    if maximum <= 0:
        return []
    selected = []
    def add(index):
        if index is not None and index not in selected and len(selected) < maximum:
            selected.append(index)
    successes = [i for i, row in enumerate(rows) if row["final_success"]]
    failures = [i for i, row in enumerate(rows) if not row["final_success"]]
    if successes:
        add(max(successes, key=lambda i: rows[i]["return"]))
    if failures:
        add(min(failures, key=lambda i: rows[i]["return"]))
        add(min(failures, key=lambda i: rows[i]["duration_seconds"]))
    add(max(range(len(rows)), key=lambda i: rows[i]["max_hold_seconds"]))
    for index in range(len(rows)):
        add(index)
    return selected


def spatial_friction_summary(rows, settings, bins=4):
    """Rail statistics over evaluated episodes and success rate per severity bin."""
    def stats(name):
        values = np.array([row[name] for row in rows], dtype=float)
        return {"mean": float(values.mean()), "min": float(values.min()), "max": float(values.max())}
    severity = np.array([row["spatial_friction_severity"] for row in rows], dtype=float)
    low, high = settings.severity_range
    edges = np.linspace(low, high, bins + 1) if high > low else np.array([low, high])
    by_severity = []
    for index in range(len(edges) - 1):
        last = index == len(edges) - 2
        selected = [row for row, value in zip(rows, severity)
                    if edges[index] <= value and (value <= edges[index + 1] if last else value < edges[index + 1])]
        by_severity.append({"severity": [float(edges[index]), float(edges[index + 1])], "episodes": len(selected),
                            "success_rate": (float(np.mean([row["final_success"] for row in selected]))
                                             if selected else None)})
    return {"max_peak_to_peak_N": settings.max_peak_to_peak_N, "interpolation": settings.interpolation,
            "peak_to_peak_n": stats("spatial_friction_peak_to_peak_n"),
            "max_abs_offset_n": stats("spatial_friction_max_abs_offset_n"),
            "amplitude_n": stats("spatial_friction_amplitude_n"), "severity": stats("spatial_friction_severity"),
            "difficulty": stats("spatial_friction_difficulty"), "bump_count": stats("spatial_friction_bump_count"),
            "transition_count": stats("spatial_friction_transition_count"),
            "success_by_severity": by_severity}


def _inspection_environment(environment, simulator, episode_seconds, reference_period_seconds):
    """Apply a standalone duration/reference-period override; returns (environment, period_steps)."""
    dt = simulator.control_dt
    changes = {}
    if episode_seconds is not None:
        seconds = float(episode_seconds)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("episode_seconds must be finite and positive")
        if environment.include_time:
            raise ValueError("This policy observes the episode clock (include_time); "
                             "its episode length cannot be changed")
        changes["episode_seconds"] = max(1, round(seconds / dt)) * dt
        if environment.task == "tracking":
            # Keep tracking: a reached reference is replaced instead of ending the episode.
            changes["reference_end_on_reach"] = False
    period_steps = 0
    if reference_period_seconds:
        period = float(reference_period_seconds)
        if not math.isfinite(period) or period < 0:
            raise ValueError("reference_period_seconds must be finite and nonnegative")
        if environment.task != "tracking":
            raise ValueError("A reference period applies only to the tracking task")
        period_steps = max(1, round(period / dt))
    if changes:
        environment = replace(environment, **changes)
        environment.validate(simulator)
    return environment, period_steps


def evaluate_snapshot(snapshot, output, *, episodes=None, seed=None, seeds=None,
                      friction_scale=None, device="cpu", record_episodes=None,
                      stop_requested=None, episode_seconds=None, reference_period_seconds=None,
                      reward_inputs=None):
    """Return real metrics for a complete batch and write selected full replays.

    ``episode_seconds`` overrides the saved episode length (inspection only). For the
    tracking task it also keeps the episode running after a reached reference, which
    is replaced by a new one. ``reference_period_seconds`` additionally draws a new
    reference at that fixed period, whether or not the current one was reached.
    ``reward_inputs`` fixes the values of environment.reward_inputs (one per input) instead
    of drawing them per episode, e.g. to test a policy at its deployment setting.
    """
    selected_device = resolve_device(device)
    actor, metadata, config = load_actor_snapshot(snapshot, selected_device)
    torch.set_num_threads(config.training.torch_threads)
    stage_index = metadata.get("stage_index", 0)
    environment = environment_settings(config, snapshot_metadata=metadata)
    default_count = (config.gate_for(stage_index).validation_episodes
                     if config.learning_schedule.enabled else config.evaluation.episodes)
    count = default_count if episodes is None else int(episodes)
    if seeds is None:
        start = config.evaluation.seed if seed is None else int(seed)
        seeds = list(range(start, start + count))
    else:
        seeds = list(seeds)
        count = len(seeds)
    if count < 1 or len(set(seeds)) != count or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds):
        raise ValueError("Evaluation requires distinct nonnegative integer seeds")
    active, environment_kwargs = active_environment(
        config, snapshot_metadata=metadata, friction_override=friction_scale)
    environment, period_steps = _inspection_environment(
        environment, active, episode_seconds, reference_period_seconds)
    scale = metadata["friction_scale"] if friction_scale is None else float(friction_scale)
    from .adaptive_context import metadata_range
    policy_context = stage_context(config, metadata.get("stage_index", 0),
                                   adaptive_snapshot=metadata_range(config, metadata))
    if not (config.staged_curriculum.enabled or config.learning_schedule.enabled):
        policy_context["friction_range"] = [metadata["friction_scale"]] * 2
    context = {**policy_context,
               "friction_range": list(environment_kwargs.get("friction_scale_range",
                                      policy_context["friction_range"] if config.learning_schedule.enabled else (scale, scale)))}
    if friction_scale is not None and config.learning_schedule.enabled:
        context["randomization"] = {key: value for key, value in context["randomization"].items()
                                    if key != "friction_scale"}
    maximum_records = config.evaluation.record_episodes if record_episodes is None else int(record_episodes)
    if maximum_records < 0:
        raise ValueError("record_episodes must be nonnegative")
    output = Path(output).expanduser().resolve()
    if (output / "summary.json").exists():
        raise FileExistsError("Choose a new evaluation directory to preserve the prior result")
    output.mkdir(parents=True, exist_ok=True)
    env = TorchRLCartPoleEnv(active, num_envs=count, device=selected_device,
                            dtype=getattr(torch, config.training.dtype), seed=seeds[0],
                            reward_config=config.reward,
                            **asdict(environment), **environment_kwargs)
    if reward_inputs is not None:
        if not env.reward_input_count:
            raise ValueError("This policy has no reward inputs (environment.reward_inputs)")
        env.set_fixed_reward_inputs(reward_inputs)
    current = env.reset(seeds=torch.tensor(seeds, device=selected_device, dtype=torch.int64))
    simulator = env.simulator
    multiobjective = None
    objective_spec = config.multiobjective if config.constrained_multiobjective else None
    physical_monitor = config.adaptive_curriculum or metadata.get("purpose") in (
        "adr_benchmark", "hpo_tuning", "hpo_confirmation")
    if objective_spec is None and physical_monitor:
        from .multiobjective_config import MultiobjectiveConfig
        objective_spec = MultiobjectiveConfig(window_seconds=environment.success_hold_seconds,
            angle_limit_deg=environment.success_angle_deg, position_limit=env.success_cart_position,
            x_reference=env.success_cart_position, angle_reference_deg=environment.success_angle_deg,
            u_reference=active.input_voltage_limit, signal_source="measurement")
    if objective_spec is not None:
        from .multiobjective_metrics import MultiobjectiveAccumulator
        multiobjective = MultiobjectiveAccumulator(
            objective_spec, num_envs=count, dt=active.control_dt,
            horizon_steps=env.max_steps, device=selected_device)
    # Legacy plants already have their fixed scale baked into SimulatorConfig;
    # staged plants retain the full target coefficients and scale each row.
    sampled_friction = simulator.episode_friction_scale * (
        1.0 if (config.staged_curriculum.enabled or config.learning_schedule.enabled) else scale)
    samples = env.max_steps + 1
    # Allocate once on the evaluation device. The learner never handles these
    # full trajectories, and recording does not copy a CUDA sample every frame.
    arrays = None
    if maximum_records:
        arrays = {
            "state": torch.empty((samples, count, 4), device=selected_device, dtype=simulator.dtype),
            "observation": torch.empty((samples, count, 2), device=selected_device, dtype=torch.float32),
            "history": torch.empty((samples, count, config.observation_dim), device=selected_device),
        }
        if "reward_context" in current.keys():
            arrays["reward_context"] = torch.empty((samples, count, 3), device=selected_device)
            arrays["reward_context"][0] = current["reward_context"]
        if env.tracking:
            # Tracking task: reference to track at each sample and the reward's tracking inputs
            # (rewards.REFERENCE_COLUMNS: reference used, reached, in_*, targets_reached, first_*, delta_*).
            arrays["reference"] = torch.empty((samples, count), device=selected_device)
            arrays["reference"][0] = current["reference"].squeeze(-1)
            arrays["reward_reference"] = torch.empty((samples, count, current["reward_reference"].shape[-1]),
                                                     device=selected_device)
            arrays["reward_reference"][0] = current["reward_reference"]
        if env.reward_input_count:
            arrays["reward_inputs"] = torch.empty((samples, count, env.reward_input_count), device=selected_device)
            arrays["reward_inputs"][0] = current["reward_inputs"]
        for key in ("action_voltage", "normalized_action", "applied_voltage", "force_applied",
                    "friction_force", "reward"):
            arrays[key] = torch.zeros((samples, count), device=selected_device)
        for key in ("friction_scale", "minimum_clearance"):
            arrays[key] = torch.zeros((samples, count), dtype=simulator.dtype, device=selected_device)
        arrays["input_delay_samples"] = torch.zeros((samples, count), dtype=torch.int64, device=selected_device)
        if config.adaptive_curriculum:
            arrays["range_version"] = simulator.episode_range_version.expand(samples, -1).clone()
        for key in ("terminated", "truncated", "sticking", "rail_hit", "clearance_violation", "boundary_violation"):
            arrays[key] = torch.zeros((samples, count), dtype=torch.bool, device=selected_device)
        arrays["state"][0] = simulator.state
        arrays["observation"][0] = simulator.measurement
        arrays["history"][0] = current["observation"]
        arrays["friction_scale"][0] = sampled_friction
        arrays["input_delay_samples"][0] = simulator.input_delay_samples
        arrays["minimum_clearance"][0] = simulator.minimum_clearance
    initial_state = simulator.state.detach().cpu().numpy().copy()
    initial_inputs = env._reward_inputs.detach().cpu().numpy().copy()   # constant within an episode
    square_voltage = torch.zeros(count, device=selected_device)
    square_applied_voltage = torch.zeros_like(square_voltage)
    swing_up = torch.zeros(count, device=selected_device, dtype=torch.bool)
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    last_index = 0
    try:
        with torch.inference_mode():
            for index in range(1, samples):
                if index % 32 == 1 and stop_requested and stop_requested():
                    raise EvaluationCancelled("Independent evaluation was cancelled; its partial batch cannot qualify a stage")
                alive = ~current["done"].squeeze(-1)
                action = actor_action(actor, current["observation"], deterministic=True)
                transition = env.step(current.set("action", action))
                current = transition["next"]
                if period_steps and index % period_steps == 0:
                    # Timed reference change: the policy sees the new reference from the next action on.
                    observation, reference = env.retarget(torch.ones_like(alive))
                    current.set("observation", observation)
                    current.set("reference", reference)
                volts = action.squeeze(-1) * simulator.voltage_limit
                applied_volts = simulator.last_applied_force / simulator.parameter("force_per_volt")
                square_voltage += volts.square() * alive
                square_applied_voltage += applied_volts.square() * alive
                swing_up |= alive & (simulator.measurement[:, 1].abs() <= env.success_angle + 1e-7)
                if multiobjective is not None:
                    selected_signals = (simulator.state[:, (0, 2)] if objective_spec.signal_source == "state"
                                        else simulator.measurement)
                    multiobjective.update(
                        step=current["step_count"], x=selected_signals[:, 0], phi=selected_signals[:, 1],
                        command_voltage=volts, active=alive, terminated=current["terminated"],
                        signals_valid=(torch.isfinite(simulator.state).all(-1)
                                       & torch.isfinite(simulator.measurement).all(-1)),
                        truncated=current["truncated"], boundary_violation=simulator.termination_contact)
                if arrays is not None:
                    arrays["state"][index] = simulator.state
                    arrays["observation"][index] = simulator.measurement
                    arrays["history"][index] = current["observation"]
                    if "reward_context" in arrays:
                        arrays["reward_context"][index] = current["reward_context"]
                    if "reference" in arrays:
                        arrays["reference"][index] = current["reference"].squeeze(-1)
                        arrays["reward_reference"][index] = current["reward_reference"]
                    if "reward_inputs" in arrays:
                        arrays["reward_inputs"][index] = current["reward_inputs"]
                    for key, value in (("action_voltage", volts), ("normalized_action", action[:, 0]),
                                       ("applied_voltage", applied_volts),
                                       ("force_applied", simulator.last_applied_force),
                                       ("friction_force", simulator.friction_force),
                                       ("reward", current["reward"].squeeze(-1)),
                                       ("terminated", current["terminated"].squeeze(-1)),
                                       ("truncated", current["truncated"].squeeze(-1)),
                                       ("sticking", simulator.sticking), ("rail_hit", simulator.rail_hit),
                                       ("clearance_violation", simulator.clearance_violation),
                                       ("boundary_violation", simulator.termination_contact),
                                       ("minimum_clearance", simulator.minimum_clearance),
                                       ("friction_scale", sampled_friction),
                                       ("input_delay_samples", simulator.input_delay_samples)):
                        arrays[key][index] = value
                last_index = index
                # CPU-only early exit; CUDA runs a fixed maximum horizon with
                # masked completed rows, avoiding per-frame host scalar reads.
                if selected_device.type == "cpu" and bool(current["done"].all()):
                    break
        final = {key: current[key].detach().cpu().numpy().reshape(count) for key in
                 ("step_count", "episode_return", "rail_hit", "is_success", "final_success",
                  "hold_time", "max_hold_time", "balanced_time", "terminated", "truncated", "episode_id",
                  "clearance_violation", "minimum_clearance")}
        if env.tracking:
            final["targets_reached"] = current["targets_reached"].detach().cpu().numpy().reshape(count)
        final["minimum_clearance"] = simulator.minimum_clearance.detach().cpu().numpy()
        actual_friction = sampled_friction.detach().cpu().numpy()
        actual_delay = simulator.episode_delay.detach().cpu().numpy()
        delay_value = float if simulator.continuous_delay else int
        denominators = current["step_count"].squeeze(-1).clamp(min=1)
        rms = (square_voltage / denominators).sqrt().cpu().numpy()
        applied_rms = (square_applied_voltage / denominators).sqrt().cpu().numpy()
        swings = swing_up.cpu().numpy()
        rows = []
        for i, episode_seed in enumerate(seeds):
            rows.append({"episode": i, "seed": episode_seed, "episode_id": int(final["episode_id"][i]),
                         "policy_transitions": metadata.get("transitions", 0),
                         "policy_gradient_updates": metadata.get("gradient_updates", 0),
                         "reward_revision": config.reward.revision,
                         "steps": int(final["step_count"][i]),
                         "duration_seconds": int(final["step_count"][i]) * active.control_dt,
                         "return": float(final["episode_return"][i]),
                         "rail_hit": bool(final["rail_hit"][i]), "swing_up": bool(swings[i]),
                         "clearance_violation": bool(final["clearance_violation"][i]),
                         "boundary_violation": bool(final["rail_hit"][i] or final["clearance_violation"][i]),
                         "minimum_clearance": float(final["minimum_clearance"][i]),
                         "friction_scale": float(actual_friction[i]),
                         "input_delay_samples": delay_value(actual_delay[i]),
                         "input_delay_seconds": delay_value(actual_delay[i]) * active.control_dt,
                         "success": bool(final["is_success"][i]),
                         "final_success": bool(final["final_success"][i]),
                         "final_hold_seconds": float(final["hold_time"][i]),
                         "max_hold_seconds": float(final["max_hold_time"][i]),
                         "balanced_seconds": float(final["balanced_time"][i]),
                         "rms_voltage": float(rms[i]), "rms_applied_voltage": float(applied_rms[i]),
                         "terminated": bool(final["terminated"][i]), "truncated": bool(final["truncated"][i]),
                         "initial_state": initial_state[i].tolist(),
                         **({"reward_inputs": initial_inputs[i].tolist()} if env.reward_input_count else {})})
        if env.tracking:
            for row, reached in zip(rows, final["targets_reached"].tolist()):
                row["targets_reached"] = int(reached)
        if config.adaptive_curriculum:
            for row, version in zip(rows, simulator.episode_range_version.detach().cpu().tolist()):
                row["range_version"] = version
        spatial_info = {name: value.detach().cpu().tolist()
                        for name, value in getattr(simulator, "spatial_episode_info", dict)().items()}
        for name, values in spatial_info.items():
            for row, value in zip(rows, values):
                row[name] = float(value)
        multiobjective_summary = None
        if multiobjective is not None:
            objective_rows, multiobjective_summary = multiobjective.finalize(context={
                "simulator": simulator_to_dict(active), "environment": asdict(environment),
                "active_dynamics": context, "evaluation_episodes": count, "deterministic": True,
                "simulator_version": simulator_version(active), "rng_version": RNG_VERSION,
            })
            for row, objective_row in zip(rows, objective_rows):
                if config.constrained_multiobjective:
                    row["legacy_final_success"] = row["final_success"]
                    row.update(objective_row)
                    row["final_success"] = objective_row["mo_feasible"]
                else:
                    # New ADR/HPO tasks use an explicit complete final window.
                    # Legacy/fixed-stage evaluations keep their old hold rule.
                    row["legacy_final_success"] = row["final_success"]
                    row.update({key.replace("mo_", "balance_", 1): value for key, value in objective_row.items()})
                    row["final_success"] = objective_row["mo_feasible"]
        summary = {
            # Independent evaluation never creates or consults a restart archive.
            **evaluation_start_fields(training_uses_state_restarts=config.state_restarts.enabled),
            "deterministic": True, "evaluation_complete": True, "episodes": count,
            "episode_seconds": environment.episode_seconds, "seeds": seeds,
            "final_success_rate": float(np.mean([r["final_success"] for r in rows])),
            "success_rate": float(np.mean([r["success"] for r in rows])),
            "swing_up_success_rate": float(np.mean([r["swing_up"] for r in rows])),
            "rail_hit_rate": float(np.mean([r["rail_hit"] for r in rows])),
            "clearance_violation_rate": float(np.mean([r["clearance_violation"] for r in rows])),
            "boundary_violation_rate": float(np.mean([r["boundary_violation"] for r in rows])),
            "minimum_clearance": float(np.min([r["minimum_clearance"] for r in rows])),
            "mean_minimum_clearance": float(np.mean([r["minimum_clearance"] for r in rows])),
            "operating_clearance": env.operating_clearance,
            "operating_limit": simulator.operating_limit,
            "mean_return": float(np.mean([r["return"] for r in rows])),
            **({"task": "tracking", "mean_targets_reached": float(np.mean([r["targets_reached"] for r in rows])),
                "reference_success_targets": env.tracking_settings["reference_success_targets"]}
               if env.tracking else {}),
            "balanced_seconds": float(np.mean([r["balanced_seconds"] for r in rows])),
            "mean_max_hold_seconds": float(np.mean([r["max_hold_seconds"] for r in rows])),
            "rms_voltage": float(np.sqrt(np.mean(np.square(rms)))),
            "rms_applied_voltage": float(np.sqrt(np.mean(np.square(applied_rms)))),
            "policy_friction_scale": metadata["friction_scale"], "friction_scale": scale,
            "friction_scale_range": context["friction_range"],
            "input_delay_range": context["delay_range"],
            "active_dynamics": context, "policy_active_dynamics": policy_context,
            "friction_override": friction_scale is not None,
            "checkpoint_id": metadata["checkpoint_id"], "config_hash": metadata["config_hash"],
            "policy_transitions": metadata.get("transitions", 0),
            "policy_gradient_updates": metadata.get("gradient_updates", 0),
            "policy_created_utc": metadata.get("created_utc", metadata.get("saved_utc")),
            "started_utc": started_utc,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "algorithm": config.algorithm,
            "reward_revision": config.reward.revision, "reward_hash": config.reward.digest,
            "reward_engine_version": REWARD_ENGINE_VERSION,
            "reward": config.reward.to_dict(),
            "total_episode_steps": sum(row["steps"] for row in rows),
            "total_simulated_seconds": sum(row["duration_seconds"] for row in rows),
            "simulator_version": simulator_version(active), "rng_version": RNG_VERSION,
            "policy_simulator_version": metadata["simulator_version"],
            "success_angle_deg": environment.success_angle_deg,
            "success_cart_position": env.success_cart_position,
            "success_hold_seconds": environment.success_hold_seconds,
            "wall_seconds": time.perf_counter() - started,
        }
        if multiobjective_summary is not None and config.constrained_multiobjective:
            summary["multiobjective"] = multiobjective_summary
        if spatial_info:
            summary["spatial_friction"] = spatial_friction_summary(rows, simulator.spatial)
        if physical_monitor:
            summary["physical_objectives"] = multiobjective_summary
            summary["success_signal_source"] = objective_spec.signal_source
            summary["success_definition"] = "all final-window poststep samples satisfy both hard requirements; complete horizon and no boundary contact"
        if config.adaptive_curriculum:
            summary["adaptive_range"] = metadata_range(config, metadata)
        replays = []
        if arrays is not None:
            selected = _representative_indices(rows, min(maximum_records, count))
            for i in selected:
                length = rows[i]["steps"] + 1
                episode_arrays = {key: value[:length, i].detach().cpu().numpy().copy()
                                  for key, value in arrays.items()}
                episode_arrays["t"] = np.arange(length, dtype=np.float64) * active.control_dt
                path = output / "replays" / f"episode_{i:03d}_seed_{seeds[i]}.npz"
                save_episode(path, episode_arrays, {
                    "simulator_version": simulator_version(active), "config_hash": metadata["config_hash"],
                    "rng_version": RNG_VERSION, "policy_simulator_version": metadata["simulator_version"],
                    "policy_checkpoint_id": metadata["checkpoint_id"], "seed": seeds[i],
                    "algorithm": config.algorithm,
                    "run_id": metadata.get("run_id"), "episode_id": rows[i]["episode_id"],
                    "policy_transitions": metadata.get("transitions", 0),
                    "policy_gradient_updates": metadata.get("gradient_updates", 0),
                    "policy_created_utc": metadata.get("created_utc", metadata.get("saved_utc")),
                    "runtime_revision": metadata.get("runtime_revision", 0),
                    **({"adaptive_range": metadata_range(config, metadata),
                        "episode_range_version": rows[i]["range_version"]} if config.adaptive_curriculum else {}),
                    **({"fixed_benchmark_source": {key: metadata.get(key) for key in
                        ("source_checkpoint_id", "source_snapshot_sha256", "source_config_hash", "source_active_dynamics",
                         "benchmark_config_hash", "purpose")}}
                       if metadata.get("gate_eligible") is False else {}),
                    **({"multiobjective": config.multiobjective.to_dict(),
                        "multiobjective_spec_hash": multiobjective_summary["spec_hash"],
                        "multiobjective_context_hash": multiobjective_summary["context_hash"]}
                       if multiobjective_summary is not None and config.constrained_multiobjective else {}),
                    "reward": config.reward.to_dict(), "reward_hash": config.reward.digest,
                    "reward_revision": config.reward.revision,
                    "reward_engine_version": REWARD_ENGINE_VERSION,
                    "steps": rows[i]["steps"], "duration_seconds": rows[i]["duration_seconds"],
                    "friction_profile": {"fraction_of_target": rows[i]["friction_scale"],
                                         "range_of_target": context["friction_range"],
                                         "target": (simulator_to_dict(simulator.episode_config(i))
                                                    if config.learning_schedule.enabled else simulator_to_dict(config.simulator))},
                    "active_dynamics": context, "policy_active_dynamics": policy_context,
                    "episode_dynamics": {"friction_scale": rows[i]["friction_scale"],
                                         "input_delay_samples": rows[i]["input_delay_samples"],
                                         "simulator_parameters": simulator_to_dict(simulator.episode_config(i))},
                    "input_delay_samples": rows[i]["input_delay_samples"],
                    "input_delay_range": context["delay_range"],
                    **({"spatial_friction": simulator.spatial_friction_profile(int(i), 256)} if spatial_info else {}),
                    "operating_clearance": env.operating_clearance,
                    "operating_limit": simulator.episode_config(i).position_limit - environment.operating_clearance,
                    "simulator": (simulator_to_dict(simulator.episode_config(i)) if config.learning_schedule.enabled else simulator_to_dict(active)),
                    "environment": asdict(environment),
                    "sample_dt": active.control_dt, "control_dt": active.control_dt,
                    "policy_friction_scale": metadata["friction_scale"], "metrics": rows[i],
                    "units": {"clearance_violation": "bool", "boundary_violation": "bool",
                              "minimum_clearance": "m from physical rail", "friction_scale": "fraction of target",
                              "input_delay_samples": "control samples"},
                    "recorded_utc": datetime.now(timezone.utc).isoformat(),
                })
                replays.append(str(path))
        with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        result = {"summary": summary, "episodes": rows, "replays": replays,
                  "snapshot": metadata, "output_dir": str(output)}
        write_json_atomic(output / "summary.json", result)
        return result
    finally:
        env.close()


_IDENTITY_FIELDS = ("request_id", "run_id", "snapshot_id", "snapshot_path", "config_hash",
                    "stage_index", "friction_scale", "snapshot_transitions", "snapshot_updates",
                    "seeds", "episode_seconds", "snapshot_actor_updates", "runtime_revision",
                    "reward_revision", "reward_hash", "active_dynamics")


def evaluate_request(request, *, device="cpu", stop_requested=None):
    if request.get("kind") == "adaptive":
        from .adaptive_evaluation import evaluate_adaptive_request
        return evaluate_adaptive_request(request, device=device, stop_requested=stop_requested)
    if request.get("kind") == "protection":
        from .protection_evaluation import ProtectionEvaluationCancelled, evaluate_protection_request
        try:
            return evaluate_protection_request(request, device=device, stop_requested=stop_requested)
        except ProtectionEvaluationCancelled as error:
            raise EvaluationCancelled(str(error)) from error
    if request.get("schema_version") != 1:
        raise ValueError("Unsupported evaluation request schema")
    _, info, config = load_actor_snapshot(request["snapshot_path"], "cpu")
    active_environment(config, snapshot_metadata=info)
    expected = {"snapshot_id": info["checkpoint_id"], "config_hash": info["config_hash"],
                "run_id": info.get("run_id"), "stage_index": info["stage_index"],
                "friction_scale": info["friction_scale"], "snapshot_transitions": info["transitions"],
                "snapshot_updates": info["gradient_updates"]}
    if "snapshot_actor_updates" in request:
        expected["snapshot_actor_updates"] = info.get("actor_updates")
    for key in ("runtime_revision", "reward_revision", "reward_hash", "active_dynamics"):
        if key in request:
            expected[key] = info.get(key)
    if any(request.get(key) != value for key, value in expected.items()):
        raise ValueError("Gate request does not identify the exact published actor/stage/configuration")
    environment = environment_settings(config, snapshot_metadata=info)
    if request.get("episode_seconds") != environment.episode_seconds:
        raise ValueError("Gate request episode duration differs from the saved qualification rule")
    if len(request.get("seeds", [])) != config.gate_for(info.get("stage_index", 0)).validation_episodes:
        raise ValueError("Gate request must evaluate the full configured batch")
    result = evaluate_snapshot(info["checkpoint_path"], request["output_dir"],
                               seeds=request["seeds"], device=device, stop_requested=stop_requested)
    return {"schema_version": 1, **{key: request[key] for key in _IDENTITY_FIELDS if key in request},
            "status": "complete", **result}


class _WorkerLock:
    """OS lock releases on process exit, including on Windows."""
    def __init__(self, path):
        self.path, self.handle = Path(path), None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        self.handle.seek(0, 2)
        if self.handle.tell() == 0:
            self.handle.write(b"0")
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.handle.close()
            raise RuntimeError("An evaluator is already watching this run")
        return self

    def __exit__(self, *exc):
        self.handle.close()


def _run_identity(run_dir):
    for name in ("status.json", "metadata.json"):
        try:
            value = read_json(run_dir / name)
            if isinstance(value, dict) and value.get("run_id"):
                return value["run_id"]
        except (OSError, ValueError):
            pass
    return None


def _run_finished(run_dir, terminal, expected_run_id):
    """Terminal metadata also closes a run whose last status refresh was blocked."""
    state = {}
    try:
        loaded = read_json(run_dir / "status.json")
        state = loaded if isinstance(loaded, dict) else {}
        if (state.get("status") in terminal and
                (expected_run_id is None or state.get("run_id") == expected_run_id)):
            return True
    except (OSError, ValueError):
        pass
    identity = expected_run_id or state.get("run_id")
    if identity is None:
        return False
    try:
        metadata = read_json(run_dir / "metadata.json")
        return (isinstance(metadata, dict) and metadata.get("run_id") == identity
                and metadata.get("status") in terminal)
    except (OSError, ValueError):
        return False


def run_worker(run_dir, *, device="cpu", poll_seconds=2.0, once=False):
    run_dir = Path(run_dir).expanduser().resolve()
    stop = run_dir / "EVALUATOR_STOP"
    requests = run_dir / "evaluation" / "requests"
    results = run_dir / "evaluation" / "results"
    requests.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    terminal = {"complete", "completed", "budget_exhausted", "stopped", "finished", "failed", "error"}
    with _WorkerLock(run_dir / "evaluation" / "worker.lock"):
        expected_run_id = _run_identity(run_dir)
        print(f"Independent evaluator watching {run_dir} on {device}.", flush=True)
        while not stop.exists():
            handled = False
            for path in sorted(requests.glob("*.json")):
                destination = results / path.name
                if destination.exists():
                    continue
                handled = True
                request = {}
                try:
                    request = read_json(path)
                    if request.get("kind") == "protection":
                        print(f"Protection {request.get('phase')} evaluation of {request.get('snapshot_id')} "
                              f"on {len(request.get('scenarios', []))} scenario group(s).", flush=True)
                    else:
                        print(f"Evaluating {request.get('snapshot_id')} at friction {request.get('friction_scale'):.0%}.", flush=True)
                    result = evaluate_request(request, device=device, stop_requested=stop.exists)
                except EvaluationCancelled as exc:
                    result = {"schema_version": 1, **{k: request.get(k) for k in _IDENTITY_FIELDS},
                              "status": "cancelled", "error": str(exc)}
                except Exception as exc:
                    result = {"schema_version": 1, **{k: request.get(k) for k in _IDENTITY_FIELDS},
                              "status": "error", "error": f"{type(exc).__name__}: {exc}"}
                    print(result["error"], flush=True)
                write_json_atomic(destination, result)
                if stop.exists():
                    break
            if once:
                break
            if _run_finished(run_dir, terminal, expected_run_id) and not any(
                    not (results / p.name).exists() for p in requests.glob("*.json")):
                break
            if not handled:
                time.sleep(min(10.0, max(0.1, poll_seconds)))
        print("Evaluator finished. Learner process was not modified.", flush=True)


def start_evaluator(run_dir, device="cpu"):
    """Launch a detached worker with file logs; no GUI pipe/lifetime dependency."""
    run_dir = Path(run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "EVALUATOR_STOP").unlink(missing_ok=True)
    script = Path(__file__).resolve().parents[2] / "research_evaluate.py"
    command = [sys.executable, "-u", str(script), "--run", str(run_dir), "--watch", "--device", device]
    options = {"stdin": subprocess.DEVNULL, "cwd": str(script.parent)}
    if os.name == "nt":
        # Hidden own console: no CMD window for the worker or its console children.
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        options["start_new_session"] = True
    with (run_dir / "evaluator.log").open("ab", buffering=0) as log:
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, **options)

