"""Reproducible SB3 SAC training and sensor-only evaluation.

The actor and both critics receive the same fixed-length sensor/action history.
This module never reads a simulator state, velocity, or non-quantized position.
All reinforcement-learning updates are implemented by Stable-Baselines3.
Actions are normalized drive command voltages: default +/-10 V, with the
2.25 N/V force conversion. Motor terminal voltage is not modeled or measured.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import time
from typing import Any, Callable, Iterable

import gymnasium
import numpy as np
import stable_baselines3
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from .env import make_env
from .physics import SimulatorConfig
from .curriculum import CurriculumConfig


@dataclass
class TrainingConfig:
    """Serializable run settings; ``total_timesteps`` is additional on resume."""

    simulator: SimulatorConfig = field(default_factory=SimulatorConfig)
    history_length: int = 16
    history_stride: int = 10
    recent_action_steps: int = 3
    episode_seconds: float = 12.0
    total_timesteps: int = 3_000_000
    seed: int = 7
    num_envs: int = 8
    learning_rate: float = 3e-4
    buffer_size: int = 300_000
    learning_starts: int = 50_000
    batch_size: int = 256
    gamma: float = 0.995 ** (0.002 / 0.02)
    tau: float = 0.005
    ent_coef: str | float = "auto_0.2"
    net_arch: tuple[int, ...] = (128, 128)
    train_freq: int = 1
    gradient_steps: int | None = None
    eval_every: int = 100_000
    eval_episodes: int = 8
    eval_seed: int = 1_000_000
    test_seed: int = 2_000_000
    checkpoint_every: int = 500_000
    torch_threads: int = 1
    device: str = "cpu"
    output: str = "runs/sac_hardware_seed7"
    resume: str | None = None
    replay_buffer: str | None = None
    save_replay: bool = False
    verbose: int = 1
    stop_file: str | None = None
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    curriculum_target_simulator: SimulatorConfig | None = None

    def __post_init__(self) -> None:
        if isinstance(self.curriculum, dict):
            self.curriculum = CurriculumConfig.from_dict(self.curriculum)
        if isinstance(self.curriculum_target_simulator, dict):
            self.curriculum_target_simulator = SimulatorConfig.from_dict(self.curriculum_target_simulator)

    @property
    def effective_gradient_steps(self) -> int:
        # A vector step produces num_envs independent replay transitions.
        return self.num_envs * self.train_freq if self.gradient_steps is None else self.gradient_steps

    def validate(self) -> None:
        positive = (
            "history_length", "history_stride", "total_timesteps", "num_envs", "buffer_size",
            "batch_size", "train_freq", "eval_every", "eval_episodes",
            "checkpoint_every", "torch_threads",
        )
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.learning_starts < 0 or self.episode_seconds <= 0:
            raise ValueError("learning_starts must be nonnegative and episode_seconds positive")
        if self.history_length < 2:
            raise ValueError("history_length must be at least 2")
        for name in ("history_length", "history_stride", "recent_action_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"{name} must be an integer")
        if self.recent_action_steps < 0:
            raise ValueError("recent_action_steps must be nonnegative")
        maximum_delay = (self.simulator.input_delay_range[1] if self.simulator.input_delay_range
                         else self.simulator.input_delay_samples)
        if self.history_stride > 1 and self.recent_action_steps < maximum_delay:
            raise ValueError("recent_action_steps must cover the maximum delay when history_stride > 1")
        if self.history_stride == 1 and max(self.history_length, self.recent_action_steps) < maximum_delay:
            raise ValueError("Issued-command history must cover the maximum delay")
        if not 0 < self.gamma <= 1 or not 0 < self.tau <= 1 or self.learning_rate <= 0:
            raise ValueError("Require 0 < gamma,tau <= 1 and learning_rate > 0")
        if self.effective_gradient_steps < -1:
            raise ValueError("gradient_steps must be -1 or nonnegative")
        if not self.net_arch or any(width <= 0 for width in self.net_arch):
            raise ValueError("net_arch must contain positive layer widths")
        if self.seed < 0 or self.eval_seed < 0 or self.test_seed < 0:
            raise ValueError("Seeds must be nonnegative")
        train_seeds = set(range(self.seed, self.seed + self.num_envs))
        eval_seeds = set(range(self.eval_seed, self.eval_seed + self.eval_episodes))
        if train_seeds & eval_seeds:
            raise ValueError("Training and validation seed ranges must be disjoint")
        if self.replay_buffer and not self.resume:
            raise ValueError("--replay-buffer requires --resume")
        if not isinstance(self.curriculum, CurriculumConfig):
            raise ValueError("curriculum must be a CurriculumConfig or settings object")
        if self.curriculum_target_simulator is not None and not isinstance(self.curriculum_target_simulator, SimulatorConfig):
            raise ValueError("curriculum_target_simulator must be a SimulatorConfig or simulator settings object")
        self.curriculum.validate_episode(self.episode_seconds)
        if self.curriculum.enabled and self.effective_gradient_steps == 0:
            raise ValueError("A friction curriculum needs gradient_steps > 0 or -1; collecting data alone cannot pass a learning gate")


@dataclass
class EvaluationResult:
    summary: dict[str, Any]
    episodes: list[dict[str, Any]]
    trajectories: list[dict[str, Any]]


def _json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def configuration_dict(config: TrainingConfig) -> dict[str, Any]:
    values = asdict(config)
    # A stop file belongs to this invocation, not to a reusable experiment.
    values.pop("stop_file", None)
    simulator = values.pop("simulator")
    curriculum = values.pop("curriculum")
    curriculum_target_simulator = values.pop("curriculum_target_simulator")
    environment = {name: values.pop(name) for name in
                   ("history_length", "history_stride", "recent_action_steps", "episode_seconds")}
    return {
        "schema_version": 2,
        "algorithm": "Stable-Baselines3 SAC",
        "simulator": simulator,
        "environment": environment,
        "training": values,
        "curriculum": curriculum,
        "curriculum_target_simulator": curriculum_target_simulator,
        "observation_normalization": {
            "type": "fixed; no fitted statistics or VecNormalize",
            "frame": ["x_quantized / simulator.position_limit", "sin(phi_quantized)", "cos(phi_quantized)", "previous_issued_action"],
            "history_order": "oldest to newest; every history_stride-th frame, including the newest",
            "history_span_seconds": (config.history_length - 1) * config.history_stride * config.simulator.control_dt,
            "recent_actions": "append recent_action_steps consecutive issued commands, oldest to newest",
            "reset_padding": "repeat first sensor frame, previous_action=0",
            "dimension": 4 * config.history_length + config.recent_action_steps,
            "action": "normalized issued command voltage in [-1, 1]; command_V = action * input_voltage_limit; command_N = command_V * force_per_volt = action * force_limit; actuator applies the delayed command",
            "policy_and_critic_inputs": "identical measurement/action histories",
        },
        "actuator_command": {
            "input_voltage_limit_V": config.simulator.input_voltage_limit,
            "force_per_volt_N_per_V": config.simulator.force_per_volt,
            "voltage_meaning": "drive command voltage; motor terminal voltage is not modeled",
        },
        "reward": {"running_scale": config.simulator.control_dt / 0.02,
                   "terminal_rail_penalty": -10.0,
                   "note": "Running reward is weighted by physical time; SAC learning is not rate-invariant."},
    }


def load_configuration(path: str | Path) -> TrainingConfig:
    """Read a complete saved config or a partial JSON configuration."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a JSON object")
    accepted = {f.name for f in fields(TrainingConfig)}
    values = {key: value for key, value in raw.items() if key in accepted and key != "simulator"}
    for section in ("training", "environment"):
        part = raw.get(section, {})
        if not isinstance(part, dict):
            raise ValueError(f"{section} must be a JSON object")
        unknown = set(part) - (accepted - {"simulator"})
        if unknown:
            raise ValueError(f"Unknown configuration settings in {section}: {sorted(unknown)}")
        values.update(part)
    sim_values = raw.get("simulator", {})
    if not isinstance(sim_values, dict):
        raise ValueError("simulator must be a JSON object")
    legacy = raw.get("schema_version") == 1
    values["simulator"] = SimulatorConfig.from_dict(sim_values, legacy=legacy)
    if legacy:
        # Old checkpoints have a 64-float consecutive history and no action tail.
        values.setdefault("history_stride", 1)
        values.setdefault("recent_action_steps", 0)
        values.setdefault("gamma", 0.995)
    if "net_arch" in values:
        values["net_arch"] = tuple(values["net_arch"])
    config = TrainingConfig(**values)
    config.validate()
    return config


def _checkpoint_config(model_path: Path) -> Path:
    for directory in (model_path.parent, model_path.parent.parent):
        candidate = directory / "config.json"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("No config.json beside this checkpoint; supply --config explicitly")


def _measurement(env: gymnasium.Env) -> tuple[float, float]:
    """Read the public two-channel sensor interface, and nothing else."""
    measurement = np.asarray(env.unwrapped.last_measurement, dtype=float)
    if measurement.shape != (2,) or not np.all(np.isfinite(measurement)):
        raise ValueError("last_measurement must contain exactly finite [x_quantized, phi_quantized]")
    return float(measurement[0]), float(measurement[1])


class _EvaluationCancelled(Exception):
    """Internal cooperative cancellation; never score a partial validation."""


def evaluate_model(
    model: Any,
    sim_config: SimulatorConfig | None = None,
    history_length: int = 16,
    episode_seconds: float = 12.0,
    seeds: Iterable[int] = range(2_000_000, 2_000_020),
    deterministic: bool = True,
    record_trajectories: bool = False,
    history_stride: int = 10,
    recent_action_steps: int = 3,
    stop_requested: Callable[[], bool] | None = None,
) -> EvaluationResult:
    """Evaluate independent full episodes using only quantized sensor readings.

    Validation seeds must be separate from training seeds. Use a further unseen
    seed range for the final test, because validation selects the best model.
    Each trajectory row contains both the issued command and the delayed force
    used during the preceding step. Actual actuator commands are read only for
    offline diagnostics; the policy sees issued-command history exclusively.
    Exported voltages are drive command voltages obtained from the configured
    force conversion; they are not motor terminal voltages or extra sensors.
    Row zero is the initial sensor reading with command=force=reward=0.
    """
    sim_config = sim_config or SimulatorConfig()
    seed_list = [int(seed) for seed in seeds]
    if not seed_list or len(set(seed_list)) != len(seed_list):
        raise ValueError("Evaluation needs a nonempty list of distinct seeds")
    env = make_env(sim_config, history_length=history_length,
                   episode_seconds=episode_seconds, seed=seed_list[0],
                   history_stride=history_stride, recent_action_steps=recent_action_steps)
    episodes: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []
    # control_dt is the sensor/sample interval, not the integrator substep.
    sample_dt = float(sim_config.control_dt)
    start = time.perf_counter()
    try:
        for episode, seed in enumerate(seed_list):
            if stop_requested is not None and stop_requested():
                raise _EvaluationCancelled()
            observation, info = env.reset(seed=seed)
            episode_return = 0.0
            length = 0
            rail_hit = bool(info.get("rail_hit", False))
            success = bool(info.get("is_success", False))
            longest_hold = float(info.get("hold_time", 0.0))
            terminated = truncated = False
            if record_trajectories:
                x_q, phi_q = _measurement(env)
                trajectories.append({
                    "episode": episode, "seed": seed, "step": 0, "time_s": 0.0,
                    "x_quantized_m": x_q, "phi_quantized_rad": phi_q,
                    "commanded_action": 0.0, "commanded_force_N": 0.0,
                    "commanded_voltage_V": 0.0, "delayed_command_voltage_V": 0.0,
                    "applied_action": 0.0, "applied_force_N": 0.0, "reward": 0.0,
                    "rail_hit": rail_hit, "hold_time_s": longest_hold,
                    "is_success": success, "terminated": False, "truncated": False,
                })
            while not (terminated or truncated):
                if stop_requested is not None and stop_requested():
                    raise _EvaluationCancelled()
                action, _ = model.predict(observation, deterministic=deterministic)
                action = np.asarray(action, dtype=np.float32).reshape(1)
                observation, reward, terminated, truncated, info = env.step(action)
                length += 1
                episode_return += float(reward)
                rail_hit = rail_hit or bool(info.get("rail_hit", False))
                success = success or bool(info.get("is_success", False))
                hold = float(info.get("hold_time", 0.0))
                longest_hold = max(longest_hold, hold)
                if record_trajectories:
                    x_q, phi_q = _measurement(env)
                    commanded_action = float(np.clip(action[0], -1.0, 1.0))
                    applied_force = float(env.unwrapped.last_applied_force)
                    trajectories.append({
                        "episode": episode, "seed": seed, "step": length,
                        "time_s": length * sample_dt,
                        "x_quantized_m": x_q, "phi_quantized_rad": phi_q,
                        "commanded_action": commanded_action,
                        "commanded_force_N": commanded_action * sim_config.force_limit,
                        "commanded_voltage_V": commanded_action * sim_config.input_voltage_limit,
                        "delayed_command_voltage_V": applied_force / sim_config.force_per_volt,
                        "applied_action": applied_force / sim_config.force_limit,
                        "applied_force_N": applied_force,
                        "reward": float(reward), "rail_hit": bool(info.get("rail_hit", False)),
                        "hold_time_s": hold, "is_success": bool(info.get("is_success", False)),
                        "terminated": bool(terminated), "truncated": bool(truncated),
                    })
            episodes.append({
                "episode": episode, "seed": seed, "return": episode_return,
                "length_steps": length, "duration_s": length * sample_dt,
                "is_success": success, "rail_hit": rail_hit,
                "final_success": bool(float(info.get("hold_time", 0.0)) >= 2.0 - 1e-9 and not rail_hit),
                "max_hold_time_s": longest_hold, "final_hold_time_s": float(info.get("hold_time", 0.0)),
                "terminated": bool(terminated), "truncated": bool(truncated),
                "input_delay_samples": env.unwrapped.input_delay_samples,
            })
    finally:
        env.close()
    returns = np.asarray([row["return"] for row in episodes], dtype=float)
    summary = {
        "schema_version": 2,
        "episodes": len(episodes), "seeds": seed_list, "deterministic": deterministic,
        "simulator": sim_config.to_dict(),
        "history_length": int(history_length),
        "history_stride": int(history_stride),
        "recent_action_steps": int(recent_action_steps),
        "episode_seconds": float(episode_seconds),
        "mean_return": float(returns.mean()), "std_return": float(returns.std()),
        "min_return": float(returns.min()), "max_return": float(returns.max()),
        "success_rate": float(np.mean([row["is_success"] for row in episodes])),
        "final_success_rate": float(np.mean([row["final_success"] for row in episodes])),
        "rail_hit_rate": float(np.mean([row["rail_hit"] for row in episodes])),
        "mean_length_steps": float(np.mean([row["length_steps"] for row in episodes])),
        "mean_max_hold_time_s": float(np.mean([row["max_hold_time_s"] for row in episodes])),
        "max_hold_time_s": float(max(row["max_hold_time_s"] for row in episodes)),
        "mean_final_hold_time_s": float(np.mean([row["final_hold_time_s"] for row in episodes])),
        "wall_seconds": time.perf_counter() - start,
        "sensor_channels": ["x_quantized_m", "phi_quantized_rad"],
        "actuator_command": {
            "input_voltage_limit_V": sim_config.input_voltage_limit,
            "force_per_volt_N_per_V": sim_config.force_per_volt,
            "voltage_meaning": "drive command voltage; motor terminal voltage is not modeled",
        },
        "success_definition": (
            "At least 2 continuous seconds with measured |phi| <= 10 deg and "
            f"|x| <= {env.unwrapped.success_cart_position:.9g} m"),
        "success_cart_position_m": env.unwrapped.success_cart_position,
        "final_success_definition": "The final continuous measured goal hold is at least 2 seconds and no rail hit",
    }
    return EvaluationResult(summary, episodes, trajectories)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_evaluation(result: EvaluationResult, output: str | Path) -> None:
    """Export all metrics and measured-only traces in portable formats."""
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    _json_write(directory / "metrics.json", result.summary)
    _write_csv(directory / "episodes.csv", result.episodes)
    if result.trajectories:
        _write_csv(directory / "trajectories.csv", result.trajectories)
        columns = {
            name: np.asarray([row[name] for row in result.trajectories])
            for name in result.trajectories[0]
        }
        np.savez_compressed(directory / "trajectories.npz", **columns)


class ValidationCallback(BaseCallback):
    """Evaluate on fixed validation seeds and save lexicographically best SAC."""

    def __init__(self, config: TrainingConfig, output: Path):
        super().__init__(verbose=config.verbose)
        self.config = config
        self.output = output
        self.best_score = (-float("inf"), -float("inf"), -float("inf"))
        self.next_eval = 0
        self.next_checkpoint = 0
        self.started = 0.0
        self.last_evaluated_step = -1
        self.last_evaluated_updates = -1
        self.stop_requested = False
        self._stop_path = Path(config.stop_file).expanduser() if config.stop_file else None

    def _poll_stop(self) -> bool:
        if not self.stop_requested and self._stop_path is not None and self._stop_path.exists():
            self.stop_requested = True
            print("Stop requested; finishing training and saving the current SAC checkpoint.", flush=True)
        return self.stop_requested

    def _on_training_start(self) -> None:
        self.started = time.perf_counter()
        self.next_eval = ((self.num_timesteps // self.config.eval_every) + 1) * self.config.eval_every
        self.next_checkpoint = ((self.num_timesteps // self.config.checkpoint_every) + 1) * self.config.checkpoint_every
        best_path = self.output / "best_evaluation.json"
        if self.config.resume and best_path.exists():
            best = json.loads(best_path.read_text(encoding="utf-8"))
            self.best_score = (best.get("final_success_rate", 0.0), best["success_rate"], best["mean_return"])
        if not self._poll_stop():
            self._evaluate()

    def _evaluate(self) -> None:
        try:
            result = evaluate_model(
                self.model, self.config.simulator, self.config.history_length,
                self.config.episode_seconds,
                range(self.config.eval_seed, self.config.eval_seed + self.config.eval_episodes),
                history_stride=self.config.history_stride,
                recent_action_steps=self.config.recent_action_steps,
                stop_requested=self._poll_stop,
            )
        except _EvaluationCancelled:
            return
        summary = result.summary
        row = {"timesteps": self.num_timesteps,
               "elapsed_wall_seconds": time.perf_counter() - self.started,
               **{key: summary[key] for key in (
                   "mean_return", "std_return", "success_rate", "final_success_rate", "rail_hit_rate",
                   "mean_length_steps", "mean_max_hold_time_s", "max_hold_time_s",
                   "mean_final_hold_time_s",
               )}}
        log = self.output / "evaluations.csv"
        write_header = not log.exists() or log.stat().st_size == 0
        with log.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        self.last_evaluated_step = self.num_timesteps
        self.last_evaluated_updates = self.model._n_updates
        score = (summary["final_success_rate"], summary["success_rate"], summary["mean_return"])
        if score > self.best_score:
            self.best_score = score
            self.model.save(self.output / "best_model.zip")
            _json_write(self.output / "best_evaluation.json", {"timesteps": self.num_timesteps, **summary})
        for key in ("mean_return", "success_rate", "final_success_rate", "rail_hit_rate", "mean_max_hold_time_s"):
            self.logger.record("validation/" + key, summary[key])
        if self.verbose:
            print(f"Validation at {self.num_timesteps:,}: return={summary['mean_return']:.2f}, "
                  f"success={summary['success_rate']:.1%}, final={summary['final_success_rate']:.1%}, "
                  f"rail={summary['rail_hit_rate']:.1%}, "
                  f"hold={summary['mean_max_hold_time_s']:.2f}s", flush=True)

    def _on_step(self) -> bool:
        if self._poll_stop():
            return False
        if self.num_timesteps >= self.next_eval:
            self._evaluate()
            self.next_eval += self.config.eval_every
            if self.stop_requested:
                return False
        if self.num_timesteps >= self.next_checkpoint:
            self.model.save(self.output / "last_model.zip")
            self.next_checkpoint += self.config.checkpoint_every
        return True

    def _on_training_end(self) -> None:
        if self._poll_stop():
            return
        # SB3 calls on_step before the rollout's gradient updates. An evaluation
        # on the final transition can therefore precede the final learned policy.
        if (self.num_timesteps != self.last_evaluated_step or
                self.model._n_updates != self.last_evaluated_updates):
            self._evaluate()


def _algorithm_kwargs(config: TrainingConfig) -> dict[str, Any]:
    return {
        "learning_rate": config.learning_rate, "buffer_size": config.buffer_size,
        "learning_starts": config.learning_starts, "batch_size": config.batch_size,
        "tau": config.tau, "gamma": config.gamma,
        "train_freq": (config.train_freq, "step"),
        "gradient_steps": config.effective_gradient_steps,
        "ent_coef": config.ent_coef, "target_entropy": "auto",
        "policy_kwargs": {"net_arch": list(config.net_arch), "activation_fn": torch.nn.ReLU},
        "seed": config.seed, "device": config.device, "verbose": config.verbose,
    }


def train(config: TrainingConfig) -> Path:
    """Train SAC, write checkpoints/configuration/logs, return final checkpoint."""
    config.validate()
    if config.curriculum.enabled:
        from .curriculum_training import train_curriculum
        return train_curriculum(config)
    output = Path(config.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "config.json").exists() and not config.resume:
        raise FileExistsError(f"{output} already contains a run; choose another --output or use --resume")
    torch.set_num_threads(config.torch_threads)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if config.resume:
        resume_path = Path(config.resume).expanduser().resolve()
        saved_config_path = _checkpoint_config(resume_path)
        original = load_configuration(saved_config_path)
        if (original.history_length != config.history_length or
                original.history_stride != config.history_stride or
                original.recent_action_steps != config.recent_action_steps or
                original.episode_seconds != config.episode_seconds or
                asdict(original.simulator) != asdict(config.simulator)):
            raise ValueError("Resume requires the original simulator and observation configuration")
        if original.net_arch != config.net_arch or original.ent_coef != config.ent_coef:
            raise ValueError("Resume requires the original network architecture and entropy coefficient setting")
    constructors = [
        (lambda seed=config.seed + rank: Monitor(make_env(
            config.simulator, history_length=config.history_length,
            episode_seconds=config.episode_seconds, seed=seed,
            history_stride=config.history_stride, recent_action_steps=config.recent_action_steps,
        )))
        for rank in range(config.num_envs)
    ]
    env = DummyVecEnv(constructors)
    start = time.perf_counter()
    model = None
    try:
        if config.resume:
            model = SAC.load(
                config.resume, env=env, device=config.device,
                learning_rate=config.learning_rate, buffer_size=config.buffer_size,
                batch_size=config.batch_size, gamma=config.gamma, tau=config.tau,
                train_freq=(config.train_freq, "step"),
                gradient_steps=config.effective_gradient_steps, seed=config.seed,
            )
            if hasattr(model, "curriculum_checkpoint"):
                # Explicit fixed-physics continuation relinquishes the old gate
                # evidence. Later weights must not inherit an earlier policy's
                # curriculum qualification or completion flag.
                delattr(model, "curriculum_checkpoint")
            if config.replay_buffer:
                model.load_replay_buffer(config.replay_buffer)
                if model.replay_buffer.n_envs != config.num_envs:
                    raise ValueError("Replay buffer num_envs differs from this run")
            else:
                # A weight-only resume starts with an empty replay buffer. Collect
                # fresh exploration before resuming gradient updates.
                model.learning_starts = model.num_timesteps + config.learning_starts
            initial_steps = model.num_timesteps
        else:
            model = SAC("MlpPolicy", env, **_algorithm_kwargs(config))
            initial_steps = 0
        model.set_logger(configure(str(output), ["stdout", "csv"] if config.verbose else ["csv"]))
        record = configuration_dict(config)
        _json_write(output / "config.json", record)
        versions = {
            "python": platform.python_version(), "numpy": np.__version__,
            "torch": torch.__version__, "gymnasium": gymnasium.__version__,
            "stable_baselines3": stable_baselines3.__version__,
        }
        metadata = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "versions": versions, "device": str(model.device),
            "torch_threads": torch.get_num_threads(), "initial_timesteps": initial_steps,
            "requested_additional_timesteps": config.total_timesteps,
            "training_seeds": list(range(config.seed, config.seed + config.num_envs)),
            "validation_seeds": list(range(config.eval_seed, config.eval_seed + config.eval_episodes)),
            "suggested_test_seed_start": config.test_seed,
            "best_model_selection": "largest validation final_success_rate, then success_rate, then mean_return",
            "replay_buffer_restored": bool(config.replay_buffer),
            "reproducibility": "seeded CPU run; exact continuation also needs replay and live RNG/environment state",
            "effective_sac": {
                "policy": "MlpPolicy", "net_arch": list(model.policy.net_arch),
                "learning_rate": float(model.lr_schedule(1)), "buffer_size": model.buffer_size,
                "learning_starts": model.learning_starts, "batch_size": model.batch_size,
                "gamma": model.gamma, "tau": model.tau, "ent_coef": model.ent_coef,
                "train_freq": model.train_freq.frequency,
                "gradient_steps": model.gradient_steps, "target_entropy": model.target_entropy,
                "observation_dim": int(np.prod(model.observation_space.shape)),
                "actor_and_critic_same_history": True,
            },
        }
        _json_write(output / "metadata.json", metadata)
        callback = ValidationCallback(config, output)
        interrupted = False
        try:
            model.learn(total_timesteps=config.total_timesteps, callback=callback,
                        reset_num_timesteps=not bool(config.resume), log_interval=20,
                        progress_bar=False)
        except KeyboardInterrupt:
            interrupted = True
            print("Training interrupted; saving the current policy.", flush=True)
        final_path = output / "final_model.zip"
        model.save(final_path)
        model.save(output / "last_model.zip")
        if config.save_replay:
            model.save_replay_buffer(output / "replay_buffer.pkl")
        metadata.update({
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "final_timesteps": model.num_timesteps,
            "completed_additional_timesteps": model.num_timesteps - initial_steps,
            "wall_seconds": time.perf_counter() - start, "interrupted": interrupted,
            "stopped_by_request": callback.stop_requested,
            "replay_buffer_saved": config.save_replay,
        })
        _json_write(output / "metadata.json", metadata)
        return final_path
    finally:
        env.close()
        if model is not None and getattr(model, "_logger", None) is not None:
            model.logger.close()


def training_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train SAC from quantized cart-position and pole-angle histories.")
    parser.add_argument("--config", type=Path, help="Optional complete or partial JSON configuration")
    parser.add_argument("--steps", type=int, help="Additional environment transitions; default 3000000")
    parser.add_argument("--seed", type=int, help="Base training seed; default 7")
    parser.add_argument("--num-envs", type=int, help="Number of CPU DummyVecEnv environments; default 8")
    parser.add_argument("--history", type=int, help="Sensor/action history length; default 16")
    parser.add_argument("--history-stride", type=int, help="Sample separation between retained sensor frames; default 10")
    parser.add_argument("--recent-action-steps", type=int, help="Consecutive issued commands appended to history; default 3")
    parser.add_argument("--episode-seconds", type=float)
    parser.add_argument("--output", type=str, help="Run directory; default runs/sac_hardware_seed7")
    parser.add_argument("--eval-every", type=int, help="Validation interval in transitions; default 100000")
    parser.add_argument("--eval-episodes", type=int, help="Fixed validation episodes; default 8")
    parser.add_argument("--eval-seed", type=int)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--resume", type=str, help="Existing SB3 SAC .zip; --steps adds to its timestep count")
    parser.add_argument("--replay-buffer", type=str, help="Optional SB3 replay .pkl for resume")
    parser.add_argument("--save-replay", action="store_true", default=None, help="Also save replay_buffer.pkl (can be large)")
    parser.add_argument("--gradient-steps", type=int, help="Updates per vector rollout; default num_envs * train_freq; -1 uses rollout size")
    parser.add_argument("--learning-starts", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--buffer-size", type=int)
    parser.add_argument("--torch-threads", type=int)
    parser.add_argument("--device", type=str)
    parser.add_argument("--stop-file", type=str,
                        help="Cooperative cancellation: creating this file stops training and saves the final checkpoint")
    parser.add_argument("--quiet", action="store_true")
    curriculum_group = parser.add_mutually_exclusive_group()
    curriculum_group.add_argument("--curriculum", dest="curriculum_enabled", action="store_true", default=None,
                                  help="Start without friction and increase it only after repeated successful validation")
    curriculum_group.add_argument("--no-curriculum", dest="curriculum_enabled", action="store_false",
                                  help="Use fixed-physics SAC instead of the friction curriculum")
    parser.add_argument("--friction-increment", type=float, help="Fraction of target friction added after each passed stage; default 0.1")
    parser.add_argument("--curriculum-threshold", type=float, help="Required final success fraction; default 0.9")
    parser.add_argument("--curriculum-passes", type=int, help="Consecutive successful independent validation batches; default 3")
    parser.add_argument("--curriculum-eval-every", type=int, help="Minimum new transitions between curriculum checks; default 50000")
    parser.add_argument("--curriculum-eval-episodes", type=int, help="Independent episodes per curriculum check; default 20")
    parser.add_argument("--curriculum-min-stage-steps", type=int, help="Minimum transitions before a stage can qualify; default 50000")
    parser.add_argument("--curriculum-warmup", type=int, help="Transferred-policy replay refill before gradient updates after a friction increase; default 10000")
    args = parser.parse_args(argv)
    config_source = args.config
    if config_source is None and args.resume:
        config_source = _checkpoint_config(Path(args.resume).expanduser().resolve())
    config = load_configuration(config_source) if config_source else TrainingConfig()
    # A config documents its prior run; CLI chooses whether this invocation resumes.
    config.resume = None
    config.replay_buffer = None
    config.stop_file = None
    mappings = {"steps": "total_timesteps", "history": "history_length"}
    curriculum_mappings = {
        "curriculum_enabled": "enabled", "friction_increment": "increment",
        "curriculum_threshold": "final_success_threshold", "curriculum_passes": "consecutive_passes",
        "curriculum_eval_every": "eval_every", "curriculum_eval_episodes": "validation_episodes",
        "curriculum_min_stage_steps": "min_stage_steps", "curriculum_warmup": "transition_warmup",
    }
    curriculum_overrides = {}
    for key, value in vars(args).items():
        if key in curriculum_mappings and value is not None:
            curriculum_overrides[curriculum_mappings[key]] = value
        elif key not in ("config", "quiet") and value is not None:
            setattr(config, mappings.get(key, key), value)
    if curriculum_overrides:
        config.curriculum = replace(config.curriculum, **curriculum_overrides)
    if args.quiet:
        config.verbose = 0
    path = train(config)
    print(f"Saved SAC checkpoint: {path}", flush=True)


def evaluation_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved SAC policy on independent quantized-sensor episodes.")
    parser.add_argument("--model", type=Path, required=True, help="Path to best_model.zip or final_model.zip")
    parser.add_argument("--config", type=Path, help="Defaults to config.json beside the model")
    parser.add_argument("--output", type=Path, help="Defaults to <run>/test_evaluation")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--episode-seconds", type=float,
                        help="Override episode duration for a longer evaluation")
    parser.add_argument("--seed", type=int, help="Held-out test seed start; default from saved config (2000000)")
    parser.add_argument("--stochastic", action="store_true", help="Sample the policy; default is deterministic")
    parser.add_argument("--no-trajectories", action="store_true", help="Export metrics/episode rows only")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    config = load_configuration(args.config or _checkpoint_config(args.model.resolve()))
    seed = config.test_seed if args.seed is None else args.seed
    if seed < 0:
        parser.error("--seed must be nonnegative")
    torch.set_num_threads(config.torch_threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SAC.load(args.model, device=args.device)
    curriculum_checkpoint = getattr(model, "curriculum_checkpoint", None)
    if curriculum_checkpoint is not None:
        from .curriculum_training import validate_checkpoint_environment
        validate_checkpoint_environment(curriculum_checkpoint, config)
    # Verify the saved model/config pair before applying a diagnostic horizon
    # override. A standalone evaluation does not advance curriculum gates.
    if args.episode_seconds is not None:
        if not np.isfinite(args.episode_seconds) or args.episode_seconds <= 0:
            parser.error("--episode-seconds must be positive and finite")
        config.episode_seconds = args.episode_seconds
    expected_observation_dim = 4 * config.history_length + config.recent_action_steps
    if model.observation_space.shape != (expected_observation_dim,):
        parser.error(
            f"Checkpoint expects observation shape {model.observation_space.shape}, but this "
            f"configuration produces ({expected_observation_dim},). Use the checkpoint's original "
            "configuration for legacy evaluation; train a new policy for the hardware configuration."
        )
    result = evaluate_model(model, config.simulator, config.history_length,
                            config.episode_seconds, range(seed, seed + args.episodes),
                            deterministic=not args.stochastic,
                            record_trajectories=not args.no_trajectories,
                            history_stride=config.history_stride,
                            recent_action_steps=config.recent_action_steps)
    result.summary.update({
        "model": str(args.model.resolve()),
        "model_timesteps": int(model.num_timesteps),
        "validation_seed_overlap": bool(set(result.summary["seeds"]) &
            set(range(config.eval_seed, config.eval_seed + config.eval_episodes))),
        "training_seed_overlap": bool(set(result.summary["seeds"]) &
            set(range(config.seed, config.seed + config.num_envs))),
    })
    if isinstance(curriculum_checkpoint, dict):
        validation_seeds = set(curriculum_checkpoint["state"].get("used_seeds", []))
        result.summary["validation_seed_overlap"] = bool(set(result.summary["seeds"]) & validation_seeds)
        result.summary["curriculum"] = {
            "stage_index": curriculum_checkpoint["state"]["stage_index"],
            "friction_scale": curriculum_checkpoint["friction_scale"],
            "complete": curriculum_checkpoint["state"]["complete"],
            "target_simulator": curriculum_checkpoint["target_simulator"],
        }
    output = args.output or args.model.parent / "test_evaluation"
    save_evaluation(result, output)
    print(json.dumps(result.summary, indent=2, allow_nan=False))
    print(f"Saved evaluation: {output.resolve()}")
