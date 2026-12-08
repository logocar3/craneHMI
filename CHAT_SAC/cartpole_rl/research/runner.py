"""Headless SAC/PPO/TD3/TQC learning with independent snapshot evaluation.

The learner collects device-resident vector transitions and performs the
selected algorithm's updates. Snapshot/checkpoint files are written by threads;
evaluation runs in a separate process. Closing a viewer has no effect on this
process. A curriculum pass belongs to an immutable evaluated actor, so that
exact actor is restored before increasing friction or recording graduation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Mapping
import uuid

import torch
from tensordict import TensorDict

from .best_checkpoints import (
    discard_evaluation_candidate, import_best_pair, promote_best_pair, publish_evaluation_candidate,
)
from .checkpoints import (
    AsyncSnapshotPublisher, clone_tensor_state, is_disk_full, load_actor_payload,
    load_training_checkpoint, publish_actor_snapshot, publish_pointer,
    publish_training_checkpoint, read_json, write_json_atomic,
)
from .atomic_io import AtomicReplaceBlocked, cleanup_temporary, replace_file, temporary_sibling
from .config import ResearchConfig, config_hash, resolve_device, save_config
from .exploration import HeldRandomActions
from .environment_factory import active_environment, environment_settings, stage_context
from .schedule_state import new_progress, restore_progress, ScheduleGateView
from .algorithms import create_agent, actor_action
from .algorithm_configs import runtime_fields, optimization_fields
from .scheduling import StageLearningRateSchedule
from .multiobjective_progress import MultiobjectiveProgress
from .multiobjective_metrics import transition_costs_torch, within_objective_budgets, lexicographic_score
from .torchrl_env import TorchRLCartPoleEnv
from .restart_runtime import StateRestartRuntime
from .evaluation_origins import normal_start_problem
from .rewards import RewardConfig, validate_reward, relabel_batch_rewards
from .runtime_control import (
    acknowledge_runtime_command, pending_runtime_commands, validate_runtime_command,
)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append_csv_record(path: Path, row: Mapping[str, Any]) -> None:
    """Preserve old run columns when new stage diagnostics are introduced."""
    previous = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as handle:
            previous = next(csv.reader(handle), [])
    fields = previous + [key for key in row if key not in previous]
    if previous and fields != previous:
        temporary = temporary_sibling(path)
        try:
            with path.open(newline="", encoding="utf-8") as source, temporary.open(
                    "w", newline="", encoding="utf-8") as target:
                writer = csv.DictWriter(target, fieldnames=fields)
                writer.writeheader()
                writer.writerows(csv.DictReader(source))
                target.flush()
                os.fsync(target.fileno())
            replace_file(temporary, path)
        finally:
            cleanup_temporary(temporary)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if path.stat().st_size == 0:
            writer.writeheader()
        writer.writerow(row)


class RuntimeUpdateRejected(ValueError):
    """A user edit failed validation before any learner setting was changed."""


def _semantics(config: ResearchConfig) -> dict[str, Any]:
    """Settings that cannot change while continuing one qualified experiment."""
    values = config.to_dict()
    return {**{key: values[key] for key in ("simulator", "environment", "curriculum", "staged_curriculum", "reward")},
            "algorithm": config.algorithm, "algorithm_settings": values[config.algorithm],
            **({"multiobjective": values["multiobjective"]} if config.constrained_multiobjective else {}),
            "learning_schedule": config.learning_schedule.to_dict(),
            "random_action_hold_steps": config.training.random_action_hold_steps,
            "state_restarts": config.state_restarts.to_dict()}


def training_plan(config: ResearchConfig, stage_index=0) -> dict[str, Any]:
    """Explain counters; future time projections use the active stage's dt.

Actual elapsed time is accumulated separately across stage boundaries because
future stage durations depend on qualification and may use another sample rate.
"""
    simulator, _ = active_environment(config, stage_index)
    environment = environment_settings(config, stage_index)
    training, settings, dt = config.training, config.algorithm_config, simulator.control_dt
    rows = training.num_envs * (settings.rollout_steps if config.on_policy else training.rollout_steps)
    updates = (settings.epochs * math.ceil(rows / settings.batch_size) if config.on_policy
               else training.updates_per_batch)
    capacity = rows if config.on_policy else settings.replay_capacity
    return {
        "transitions_per_rollout": rows,
        "algorithm": config.algorithm, "on_policy": config.on_policy,
        "critic_updates_per_rollout": updates,
        "critic_updates_per_new_transition": updates / rows,
        "sampled_rows_per_new_transition": (settings.epochs if config.on_policy else updates * settings.batch_size / rows),
        "additional_budget_seconds_per_env": training.total_transitions * dt / training.num_envs,
        "nominal_random_warmup_seconds_per_env": (0.0 if config.on_policy else training.learning_starts * dt / training.num_envs),
        "nominal_stage_refill_seconds_per_env": (settings.rollout_steps * dt if config.on_policy else config.gate_for(stage_index).transition_warmup * dt / training.num_envs),
        "replay_capacity_seconds_per_env": capacity * dt / training.num_envs,
        "measurement_history_span_seconds": (environment.history_length - 1)
            * environment.history_stride * dt,
        "random_action_hold_seconds": (0.0 if config.on_policy else training.random_action_hold_steps * dt),
        "sampling_hz": 1.0 / dt,
        "time_projection_control_dt": dt,
    }


def gate_result_matches(result: Mapping[str, Any], request: Mapping[str, Any], *,
                        stage_index: int, friction_scale: float,
                        current_transitions: int, current_updates: int,
                        last_gate_updates: int, current_actor_updates: int | None = None,
                        last_gate_actor_updates: int | None = None,
                        runtime_revision: int | None = None,
                        reward_hash: str | None = None) -> tuple[bool, str]:
    """Validate asynchronous result identity before considering any metrics."""
    if result.get("schema_version") != 1:
        return False, "unsupported evaluation result"
    if result.get("status") != "complete":
        return False, "evaluation is incomplete, cancelled, or failed"
    keys = ("request_id", "run_id", "snapshot_id", "snapshot_path", "config_hash", "stage_index",
            "friction_scale", "snapshot_transitions", "snapshot_updates", "seeds", "episode_seconds")
    if any(result.get(key) != request.get(key) for key in keys):
        return False, "evaluation identity does not match the requested snapshot"
    for key in ("runtime_revision", "reward_revision", "reward_hash", "active_dynamics"):
        if key in request and result.get(key) != request[key]:
            return False, "evaluation live-settings/reward identity differs from its request"
    if runtime_revision is not None and request.get("runtime_revision", 0) != runtime_revision:
        return False, "evaluation belongs to an older live-settings revision"
    if reward_hash is not None and request.get("reward_hash") != reward_hash:
        return False, "evaluation belongs to a different reward function"
    if request["stage_index"] != stage_index or request["friction_scale"] != friction_scale:
        return False, "evaluation belongs to a different friction stage"
    if not 0 <= request["snapshot_transitions"] <= current_transitions:
        return False, "evaluation counters are ahead of the learner"
    if not last_gate_updates < request["snapshot_updates"] <= current_updates:
        return False, "evaluation did not follow new learner updates"
    if "snapshot_actor_updates" in request:
        updates = request["snapshot_actor_updates"]
        if result.get("snapshot_actor_updates") != updates:
            return False, "evaluation actor-update counter differs from its request"
        if isinstance(updates, bool) or not isinstance(updates, int) or updates < 1:
            return False, "evaluation actor-update counter is invalid"
        if (current_actor_updates is not None and updates > current_actor_updates or
                last_gate_actor_updates is not None and updates <= last_gate_actor_updates):
            return False, "evaluation did not follow new actor optimizer updates"
    summary = result.get("summary")
    if not isinstance(summary, Mapping):
        return False, "evaluation summary is missing"
    if request.get("training_uses_state_restarts") is True:
        problem = normal_start_problem(summary)
        if problem is not None:
            return False, problem
    if (summary.get("checkpoint_id") != request["snapshot_id"] or
            summary.get("config_hash") != request["config_hash"] or
            summary.get("friction_scale") != request["friction_scale"]):
        return False, "evaluation metrics identify a different actor, configuration, or friction"
    if (summary.get("seeds") != request["seeds"] or
            summary.get("episode_seconds") != request["episode_seconds"] or
            summary.get("episodes") != len(request["seeds"]) or
            summary.get("deterministic") is not True or
            summary.get("evaluation_complete") is not True):
        return False, "evaluation conditions differ from the requested test"
    for name in ("mean_return", "final_success_rate", "rail_hit_rate"):
        value = summary.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return False, f"evaluation {name} must be finite"
        if name != "mean_return" and not 0 <= value <= 1:
            return False, f"evaluation {name} must be in [0, 1]"
    if request.get("active_dynamics", {}).get("mode") in ("staged", "schedule"):
        if summary.get("active_dynamics") != request["active_dynamics"]:
            return False, "evaluation used a different episode dynamics distribution"
        for name in ("clearance_violation_rate", "boundary_violation_rate"):
            value = summary.get(name)
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) or not 0 <= value <= 1):
                return False, f"evaluation {name} must be finite and in [0, 1]"
        if summary["boundary_violation_rate"] < max(summary["rail_hit_rate"], summary["clearance_violation_rate"]):
            return False, "evaluation boundary metrics are inconsistent"
    return True, "matched"


class _RunLog:
    def __init__(self, output: Path, config: ResearchConfig, run_id: str):
        self.writer = None
        self.mlflow = None
        self.path = output / "metrics.csv"
        self.handle = self.path.open("a", newline="", encoding="utf-8")
        self.csv = None
        with self.path.open(newline="", encoding="utf-8") as previous:
            self.csv_fields = next(csv.reader(previous), [])
        if config.logging.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(output / "tensorboard"))
        if config.logging.mlflow:
            try:
                import mlflow
            except ImportError as error:
                raise RuntimeError("MLflow logging needs requirements-research-optional.txt") from error
            self.mlflow = mlflow
            uri = config.logging.mlflow_uri or "sqlite:///" + (output.parent / "mlflow.db").resolve().as_posix()
            mlflow.set_tracking_uri(uri)
            if config.logging.mlflow_uri is None and mlflow.get_experiment_by_name(config.logging.experiment) is None:
                mlflow.create_experiment(config.logging.experiment,
                    artifact_location=(output.parent / "mlflow_artifacts").resolve().as_uri())
            mlflow.set_experiment(config.logging.experiment)
            mlflow.start_run(run_name=run_id)
            mlflow.log_dict(config.to_dict(), "config.json")
            mlflow.log_params({"algorithm": config.algorithm.upper(), "seed": config.training.seed,
                               "num_envs": config.training.num_envs, "device": config.training.device})

    def _prepare_csv(self, fields):
        """Append new telemetry columns safely when continuing a v3.0 run."""
        expanded = self.csv_fields + [name for name in fields if name not in self.csv_fields]
        if self.csv_fields and expanded != self.csv_fields:
            self.handle.close()
            temporary = temporary_sibling(self.path)
            try:
                with self.path.open(newline="", encoding="utf-8") as source, temporary.open(
                        "w", newline="", encoding="utf-8") as target:
                    writer = csv.DictWriter(target, fieldnames=expanded)
                    writer.writeheader()
                    for row in csv.DictReader(source):
                        writer.writerow(row)
                    target.flush()
                    os.fsync(target.fileno())
                replace_file(temporary, self.path)
            finally:
                cleanup_temporary(temporary)
                self.handle = self.path.open("a", newline="", encoding="utf-8")
            self.csv = None
        if self.csv is None:
            self.csv_fields = expanded
            self.csv = csv.DictWriter(self.handle, fieldnames=self.csv_fields)
            if self.path.stat().st_size == 0:
                self.csv.writeheader()

    def write(self, metrics: Mapping[str, Any], transitions: int,
              actions: torch.Tensor | None = None) -> None:
        row = {"transitions": transitions, **metrics}
        self._prepare_csv(list(row))
        self.csv.writerow(row)
        self.handle.flush()
        scalars = {key: float(value) for key, value in metrics.items()
                   if isinstance(value, (int, float)) and math.isfinite(value)}
        if self.writer is not None:
            for key, value in scalars.items():
                self.writer.add_scalar(key, value, transitions)
            if actions is not None:
                self.writer.add_histogram("policy/normalized_action", actions.detach().reshape(-1)[:1024].cpu(), transitions)
        if self.mlflow is not None:
            self.mlflow.log_metrics(scalars, step=transitions)

    def evaluation(self, summary: Mapping[str, Any], transitions: int) -> None:
        scalars = {"evaluation/" + key: float(summary[key]) for key in
                   ("mean_return", "final_success_rate", "rail_hit_rate", "clearance_violation_rate",
                    "boundary_violation_rate", "minimum_clearance", "success_rate", "balanced_seconds", "rms_voltage")
                   if isinstance(summary.get(key), (int, float)) and math.isfinite(summary[key])}
        if self.writer is not None:
            for key, value in scalars.items():
                self.writer.add_scalar(key, value, transitions)
        if self.mlflow is not None:
            self.mlflow.log_metrics(scalars, step=transitions)

    def final_artifacts(self, snapshot, paths):
        """Log a small immutable actor and run evidence after training finishes."""
        if self.mlflow is None:
            return
        if snapshot is not None:
            actor_path = Path(snapshot["checkpoint_path"])
            for path in (actor_path, actor_path.with_suffix(".json")):
                self.mlflow.log_artifact(str(path), artifact_path="actor")
        for path in paths:
            if Path(path).is_file():
                self.mlflow.log_artifact(str(path), artifact_path="run")

    def close(self):
        self.handle.close()
        if self.writer is not None:
            self.writer.close()
        if self.mlflow is not None:
            self.mlflow.end_run()


class _ResearchRun:
    def __init__(self, config: ResearchConfig, output: Path, resume: Path | None,
                 stop_file: Path | None):
        if config.learning_schedule.enabled and resume is None:
            initial_reward = replace(config.resolved_stages[0].reward, revision=config.reward.revision)
            config = replace(config, reward=initial_reward).validate()
        self.config, self.output, self.resume = config, output, resume
        self.device = resolve_device(config.training.device)
        # The simulator runs on ``device``; the SAC learner may use another one
        # (typically a CPU simulator with a CUDA learner, see training.learner_device).
        learner_device = getattr(config.training, "learner_device", None)
        self.learner_device = self.device if learner_device is None else resolve_device(learner_device)
        if self.learner_device != self.device and config.algorithm not in ("sac", "td3"):
            raise ValueError("training.learner_device different from training.device is supported for SAC and TD3 only")
        self.collection_actor = None
        self.stop_path = stop_file or output / "STOP"
        # The GUI may pass the default path explicitly. It has the same
        # consumed-stop semantics as an omitted --stop-file on explicit resume.
        self.managed_stop = self.stop_path.resolve() == (output / "STOP").resolve()
        self.lock_token = None
        self.initialized = False
        self.run_id = uuid.uuid4().hex
        self.state = new_progress(config)
        self.adaptive = None
        self.adaptive_best_score = None
        if config.adaptive_curriculum:
            from .adaptive_context import adaptive_fingerprint
            from .adaptive_phases import create_adaptive_controller
            self.adaptive = create_adaptive_controller(config.learning_schedule.adaptive,
                                                       config_fingerprint=adaptive_fingerprint(config))
        self.stage_simulated_seconds_before = 0.0
        self.initial_simulated_seconds = 0.0
        self.transitions = self.initial_transitions = 0
        self.last_gate_updates = 0
        self.last_gate_actor_updates = 0
        self.warmup_until = 0 if config.on_policy else config.training.learning_starts
        self.policy_refill = False
        self.reward_history_refill_steps = 0
        self.pending_gate = None
        self.publications = []
        self.protection = None
        self.pending_checkpoint = None
        self.latest_snapshot = None
        self.latest_evaluation = None
        self.qualified_actor = None
        self.stage_best_score = None
        self.best_checkpoint_pair = None
        self.resume_source_snapshot_id = None
        self.best_history_restored = False
        self.next_eval_seed = config.evaluation.seed
        self.last_checkpoint_path = self.last_checkpoint_id = None
        self.stop_requested = False
        self.env = self.agent = self.publisher = self.checkpoint_writer = self.log = None
        self.lr_schedule = self.random_actions = None
        self.next_snapshot = config.training.snapshot_every
        self.next_checkpoint = config.training.checkpoint_every
        self.last_log_time = self.started = time.perf_counter()
        self.last_log_steps = self.last_log_updates = 0
        self.last_log_optimized_samples = 0
        self.last_metrics = {}
        self.status_write_failures = 0
        self._status_pending_failures = 0
        self._last_status_warning = -math.inf
        self.last_losses = {}
        self.last_actions = None
        self.previous_signals = {}
        self.collection_seconds = 0.0
        self.collection_events = []
        self.replay_restored = False
        self.environment_restored = False
        self.replay_migration_reason = None
        self.evaluator = None
        self.metadata = {}
        self.runtime_revision = 0
        self.control_session_id = uuid.uuid4().hex
        self.last_runtime_command = None
        self.last_control_poll = 0.0
        self.wall_seconds_before = 0.0
        self.completed_episodes = torch.zeros((), dtype=torch.int64, device=self.device)
        self.multiobjective = MultiobjectiveProgress(config.multiobjective) if config.constrained_multiobjective else None
        self.feasible_actor = None
        self.episode_costs = (torch.zeros((config.training.num_envs, 5), dtype=torch.float64, device=self.device)
                              if config.constrained_multiobjective else None)
        # Learner-only prioritized restart distribution (None when disabled).
        self.restarts = None

    @property
    def scale(self) -> float:
        return self.state.scale(self.gate_config) if self.gate_config.enabled else 1.0

    @property
    def gate_config(self):
        gate = self.config.gate_for(self.state.stage_index)
        # A success fraction below one cannot qualify mandatory requirements.
        if self.config.constrained_multiobjective:
            if isinstance(gate, ScheduleGateView):
                # This is a newly constructed view; preserve its stage ledger
                # while tightening only the active immutable gate definition.
                gate.current = replace(gate.current, final_success_threshold=1.0, rail_hit_threshold=0.0)
            else:
                gate = replace(gate, final_success_threshold=1.0, rail_hit_threshold=0.0)
        return gate

    @property
    def active_simulator(self):
        return self.env.sim_config if self.env is not None else active_environment(self.config, self.state.stage_index)[0]

    @property
    def active_environment_settings(self):
        return environment_settings(self.config, self.state.stage_index)

    @property
    def active_dynamics(self):
        return stage_context(self.config, self.state.stage_index,
                             adaptive_snapshot=None if self.adaptive is None else self.adaptive.range_snapshot())

    @property
    def curriculum_complete(self):
        return self.state.complete if self.adaptive is None else self.adaptive.target_qualified

    @property
    def friction_description(self):
        low, high = self.active_dynamics["friction_range"]
        return f"{100 * low:g}%" if low == high else f"{100 * low:g}–{100 * high:g}%"

    @property
    def stop_on_qualification(self):
        if self.adaptive is not None:
            return not self.adaptive.config.after_targets_reached.keep_training
        if self.config.constrained_multiobjective:
            return False  # Finishing the physics curriculum starts refinement.
        return not ((self.config.staged_curriculum.enabled and self.config.staged_curriculum.continue_after_complete)
                    or (self.config.learning_schedule.enabled and self.config.learning_schedule.continue_after_complete))

    def _make_env(self, stage_index=None, *, config=None):
        config = self.config if config is None else config
        index = self.state.stage_index if stage_index is None else stage_index
        metadata = None if self.adaptive is None else {"adaptive_range": self.adaptive.range_snapshot()}
        simulator, extras = active_environment(config, index, snapshot_metadata=metadata)
        environment = environment_settings(config, index)
        return TorchRLCartPoleEnv(
            simulator=simulator, num_envs=config.training.num_envs, device=self.device,
            dtype=getattr(torch, config.training.dtype), seed=config.training.seed,
            reward_config=config.reward, **asdict(environment), **extras,
        )

    def _signal_stop(self, number, frame):
        self.stop_requested = True

    def _uses_cuda(self):
        return self.device.type == "cuda" or self.learner_device.type == "cuda"

    def _record_ready_events(self):
        """CUDA events marking that state cloned so far (on any device in use) is complete."""
        events = []
        for device in dict.fromkeys(d for d in (self.device, self.learner_device) if d.type == "cuda"):
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(device))
            events.append(event)
        return events

    def _acting_actor(self):
        """The actor collection uses: the learner's own, or its refreshed copy on the simulator device."""
        if self.collection_actor is None:
            return self.agent.actor
        self.collection_actor.load_state_dict(self.agent.actor.state_dict())
        return self.collection_actor

    def _event(self, event: str, **fields):
        record = {"event": event, "utc": _utc(), "transitions": self.transitions,
                  "stage_index": self.state.stage_index, "friction_scale": self.scale,
                  "active_dynamics": self.active_dynamics, **fields}
        with (self.output / "curriculum_events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")

    def _poll_stop(self):
        if self.stop_path.exists():
            self.stop_requested = True
        return self.stop_requested

    def _time_fields(self):
        dt = self.active_simulator.control_dt
        count = self.config.training.num_envs
        total = (self.stage_simulated_seconds_before + (self.transitions - self.state.stage_started_step) * dt
                 if self.config.learning_schedule.enabled else self.transitions * dt)
        segment = total - self.initial_simulated_seconds if self.config.learning_schedule.enabled else (self.transitions - self.initial_transitions) * dt
        return {
            "wall_seconds": self.wall_seconds_before + time.perf_counter() - self.started,
            "control_dt": dt, "sampling_hz": 1.0 / dt, "num_envs": count,
            "total_simulated_seconds": total,
            "simulated_seconds_per_env": total / count,
            "segment_simulated_seconds_per_env": segment / count,
        }

    def _runtime_status(self):
        optimization = self.agent.runtime_settings()
        if not self.config.on_policy:
            optimization["updates_per_batch"] = self.config.training.updates_per_batch
        return {
            "revision": self.runtime_revision, "session_id": self.control_session_id,
            "algorithm": self.config.algorithm,
            "editable_optimization_fields": sorted(optimization_fields(self.config.algorithm)),
            "optimization": optimization, "reward": self.config.reward.to_dict(),
            "reward_hash": self.config.reward.digest,
            "last_command": self.last_runtime_command,
            "replay_reward_mode": ("fresh on-policy rollouts; reward edits discard pending samples" if self.config.on_policy
                                   else "recomputed from active reward on every sampled minibatch"),
            "reward_history_steps": self.active_environment_settings.reward_history_steps,
            "reward_history_refill_steps": self.reward_history_refill_steps,
            "schedule": self._schedule_status(),
        }

    def _validate_reward_on_replay(self, reward):
        """Check existing data on CPU before any optimizer or reward mutation.

        Applying an edit is infrequent. A bounded-chunk validation here avoids
        a malformed formula triggering an asynchronous CUDA assertion later.
        Replay itself remains unchanged; every sampled batch is relabelled.
        """
        batches = (self.agent.iter_pending_batches() if self.config.on_policy else
                   (self.agent.replay.storage.get(slice(start, min(start + 4096, len(self.agent.replay))))
                    for start in range(0, len(self.agent.replay), 4096)))
        for batch in batches:
            relabelled = relabel_batch_rewards(batch.to("cpu"), reward, self.active_simulator,
                                               history_length=self.active_environment_settings.history_length)
            if not bool(torch.isfinite(relabelled["next", "reward"]).all()):
                raise ValueError("The reward produces non-finite values on existing replay transitions")

    def _reward_version(self, reward, *, write=False):
        path = self.output / "reward_versions" / f"reward_{reward.revision:06d}.json"
        if path.exists():
            previous = read_json(path)
            if (previous.get("hash") != reward.digest or
                    previous.get("expression") != reward.expression or
                    previous.get("revision") != reward.revision):
                raise ValueError("This reward revision already has different recorded provenance")
            return
        if write:
            write_json_atomic(path, {
                **reward.to_dict(), "hash": reward.digest, "transitions": self.transitions,
                "gradient_updates": self.agent.gradient_updates, "created_utc": _utc(),
            })

    def _validate_reward(self, reward):
        validate_reward(reward, self.active_simulator,
                        history_steps=self.active_environment_settings.reward_history_steps,
                        maximum_steps=round(self.active_environment_settings.episode_seconds / self.active_simulator.control_dt))
        if self.config.learning_schedule.enabled:
            from .domain_randomization import validation_configs
            stage = self.config.resolved_stages[self.state.stage_index]
            if self.adaptive is not None:
                stage = self.config.learning_schedule.resolve_adaptive(self.config, allowed=True)
            for simulator in validation_configs(stage.simulator, stage.to_dict()["randomization"]):
                validate_reward(reward, simulator, maximum_steps=self.env.max_steps,
                                history_steps=self.active_environment_settings.reward_history_steps)

    def _prepare_runtime_command(self, command):
        """Validate the entire edit without mutating learner or disk state."""
        validate_runtime_command(command, run_id=self.run_id, current_revision=self.runtime_revision,
                                 session_id=self.control_session_id, algorithm=self.config.algorithm)
        optimization = dict(command.get("optimization") or {})
        algorithm_changes = {key: value for key, value in optimization.items() if key in runtime_fields(self.config.algorithm)}
        training_changes = ({"updates_per_batch": optimization["updates_per_batch"]}
                            if "updates_per_batch" in optimization else {})
        reward_payload = command.get("reward")
        reward_changed = reward_payload is not None
        reward = self.config.reward
        if reward_changed:
            if set(reward_payload) - {"expression", "revision", "objectives"} or "expression" not in reward_payload:
                raise ValueError("Reward updates must contain an expression; the learner assigns its revision")
            # Objectives (a vector reward) are kept unless the edit replaces them.
            reward = RewardConfig(expression=reward_payload["expression"], revision=reward.revision + 1,
                                  objectives=reward_payload.get("objectives", reward.objectives) or ())
            self._validate_reward(reward)
        # All validation, including both halves of combined edits, precedes
        # every mutation. Invalid submissions leave Adam, replay and goals intact.
        self.agent.validate_runtime_settings(algorithm_changes)
        candidate = replace(self.config, **{self.config.algorithm: replace(self.config.algorithm_config, **algorithm_changes)},
                            training=replace(self.config.training, **training_changes), reward=reward).validate()
        if reward_changed:
            self._validate_reward_on_replay(reward)
            self._reward_version(reward)
        return candidate, optimization, algorithm_changes, reward_changed

    def apply_schedule_reward(self, expression, *, reason):
        """Install a reward chosen by the learning schedule (an adaptive phase).

        Validated like a live reward edit, then committed through the same path:
        replay is relabelled on sampling, partial episodes restart, and the new
        revision is recorded. A failure here is a run error, not a rejection.
        """
        reward = replace(self.config.reward, expression=expression, revision=self.config.reward.revision + 1)
        self._validate_reward(reward)
        candidate = replace(self.config, reward=reward).validate()
        self._validate_reward_on_replay(reward)
        self._reward_version(reward)
        command_id = f"schedule-{self.runtime_revision + 1:06d}"
        applied = self._commit_runtime_update(candidate, {}, {}, True, command_id)
        self._event("schedule_reward_applied", reason=reason, reward_revision=reward.revision,
                    expression=expression)
        print(f"Reward revision {reward.revision} from the schedule ({reason}): {expression}", flush=True)
        return applied

    def _schedule_status(self):
        """Current stage/phase and ranges, for the manual schedule editor."""
        schedule = self.config.learning_schedule
        if not schedule.enabled:
            return {"mode": "none"}
        if self.adaptive is None:
            return {"mode": "stages", "stage_index": self.state.stage_index,
                    "stages": [stage.name for stage in schedule.stages]}
        adaptive = self.adaptive.config
        return {"mode": "adaptive", "phased": adaptive.phased,
                "phase_index": getattr(self.adaptive, "phase_index", 0),
                "phases": [phase.name for phase in adaptive.phases],
                "ranges": {name: list(pair) for name, pair in self.adaptive.current_ranges().items()},
                "parameters": {name: spec.to_dict() for name, spec in adaptive.parameters.items()}}

    def _prepare_schedule(self, schedule):
        """Validate a manual stage/phase/range choice without changing anything."""
        config = self.config.learning_schedule
        if not config.enabled:
            raise ValueError("Manual schedule control needs a learning_schedule (stages or adaptive)")
        if self.adaptive is None:
            if set(schedule) != {"stage"}:
                raise ValueError("This run has fixed stages: choose a stage (ranges belong to each stage's definition)")
            target = schedule["stage"]
            if target == self.state.stage_index:
                raise ValueError(f"Stage {target + 1} is already active")
            check = restore_progress(self.state.to_dict(), self.config)
            check.jump(self.transitions, target, self.config.gate_for(target))
            return {"kind": "stage", "target": target}
        if "stage" in schedule:
            raise ValueError("This run is adaptive: choose a phase and ranges, not a stage")
        controller = type(self.adaptive)(self.adaptive.config, config_fingerprint=self.adaptive.config_fingerprint)
        controller.load_state_dict(self.adaptive.state_dict())
        controller.cancel_pending_evaluation("manual schedule change")
        if controller.config.phased:
            record = controller.manual_override(schedule.get("ranges"), self.transitions,
                                                phase_index=schedule.get("phase"))
            phase = {"phase": controller.phase_index}
            expression = controller.config.phase_reward(controller.phase_index)
        else:
            if schedule.get("phase", 0) != 0:
                raise ValueError("This adaptive schedule has a single phase")
            if "ranges" not in schedule:
                raise ValueError("Choose the range to train in")
            record = controller.manual_override(schedule["ranges"], self.transitions)
            phase, expression = {}, None
        randomization = config.resolve_adaptive(self.config, controller.current_ranges(), **phase).to_dict()["randomization"]
        if expression == self.config.reward.expression:
            expression = None
        if expression is not None:
            self._validate_reward(replace(self.config.reward, expression=expression,
                                          revision=self.config.reward.revision + 1))
        return {"kind": "adaptive", "controller": controller, "randomization": randomization,
                "reward": expression, "record": record}

    def _apply_schedule_command(self, command):
        try:
            validate_runtime_command(command, run_id=self.run_id, current_revision=self.runtime_revision,
                                     session_id=self.control_session_id, algorithm=self.config.algorithm)
            plan = self._prepare_schedule(command["schedule"])
        except (ValueError, TypeError, KeyError) as error:
            raise RuntimeUpdateRejected(str(error)) from error
        self.maybe_log(force=True)
        if self.pending_gate is not None:
            self._event("evaluation_superseded", request_id=self.pending_gate["request"]["request_id"],
                        reason="manual schedule change")
            discard_evaluation_candidate(self.output, self.pending_gate["snapshot"])
        self.pending_gate = None
        self.latest_evaluation = None
        self.last_gate_updates = self.agent.gradient_updates
        self.last_gate_actor_updates = self.agent.actor_updates
        if plan["kind"] == "stage":
            previous = self.state.stage_index
            self._advance(target=plan["target"])
            applied = {"schedule": {"stage_index": self.state.stage_index, "previous_stage": previous,
                                    "stage_name": self.active_dynamics["name"]}}
        else:
            controller = plan["controller"]
            self.adaptive = controller
            self.env.update_parameter_ranges(plan["randomization"], range_version=controller.range_version)
            self._event("adaptive_manual_override", **plan["record"])
            write_json_atomic(self.output / "adaptive_state.json", controller.status(self.transitions))
            if plan["reward"] is not None:
                self.apply_schedule_reward(plan["reward"], reason="manual schedule change")
            self.metadata["adaptive"] = controller.status(self.transitions)
            write_json_atomic(self.output / "metadata.json", self.metadata)
            applied = {"schedule": {**plan["record"], "reward_changed": plan["reward"] is not None}}
            name = (f"phase {controller.phase_index + 1} {controller.phase.name}, "
                    if hasattr(controller, "phase_index") else "")
            print(f"Manual schedule change at {self.transitions:,} transitions: {name}ranges "
                  f"{controller.current_ranges()} (range v{controller.range_version}). "
                  "Future episode resets use it; the next ADR evaluation waits a full interval.", flush=True)
        self._event("schedule_manual_change", command_id=command["command_id"], **applied["schedule"])
        return applied

    def _environment_signature(self, config):
        """What the active stage's environment is built from (settings, plant, randomization)."""
        index = self.state.stage_index
        metadata = None if self.adaptive is None else {"adaptive_range": self.adaptive.range_snapshot()}
        simulator, extras = active_environment(config, index, snapshot_metadata=metadata)
        return json.dumps([asdict(environment_settings(config, index)), asdict(simulator), extras],
                          sort_keys=True, default=repr)

    def _prepare_config_change(self, changes):
        """Validate a live configuration change (live_config paths) without changing learner state."""
        from .live_config import apply_changes, describe_change, locked_changes
        locked = locked_changes(changes, self.config.algorithm)
        if locked:
            raise ValueError("Fixed for a running learner: " + "; ".join(
                f"{path}: {reason}" for path, reason in sorted(locked.items())))
        if self.adaptive is not None and any(path.startswith("learning_schedule.") for path in changes):
            raise ValueError("Adaptive schedule: choose phases and ranges in the Schedule box")
        candidate = ResearchConfig.from_dict(apply_changes(self.config.to_dict(), changes),
                                             base_dir=self.output).validate()
        index = self.state.stage_index
        # The active reward: an edited top-level reward, or the active stage's reward if that changed.
        expression, objectives = self.config.reward.expression, self.config.reward.objectives
        if any(path.startswith("reward.") for path in changes):
            expression, objectives = candidate.reward.expression, candidate.reward.objectives
        if candidate.learning_schedule.enabled and self.adaptive is None:
            old_stage = self.config.resolved_stages[index].reward
            new_stage = candidate.resolved_stages[index].reward
            if (new_stage.expression, new_stage.objectives) != (old_stage.expression, old_stage.objectives):
                expression, objectives = new_stage.expression, new_stage.objectives
        reward_changed = (expression, objectives) != (self.config.reward.expression, self.config.reward.objectives)
        reward = RewardConfig(expression=expression, revision=self.config.reward.revision + int(reward_changed),
                              objectives=objectives)
        candidate = replace(candidate, reward=reward).validate()
        section = self.config.algorithm
        live_algorithm = runtime_fields(section)
        algorithm_changes = {path.split(".", 1)[1]: getattr(candidate.algorithm_config, path.split(".", 1)[1])
                             for path in changes if path.startswith(section + ".")
                             and path.split(".", 1)[1] in live_algorithm}
        self.agent.validate_runtime_settings(algorithm_changes)
        environment_changed = self._environment_signature(candidate) != self._environment_signature(self.config)
        next_env = self._make_env(config=candidate) if environment_changed else None
        try:
            if reward_changed or environment_changed:
                settings = environment_settings(candidate, index)
                env = next_env if next_env is not None else self.env
                validate_reward(reward, env.sim_config, history_steps=settings.reward_history_steps,
                                maximum_steps=env.max_steps)
                if candidate.learning_schedule.enabled and self.adaptive is None:
                    from .domain_randomization import validation_configs
                    stage = candidate.resolved_stages[index]
                    for simulator in validation_configs(stage.simulator, stage.to_dict()["randomization"]):
                        validate_reward(reward, simulator, maximum_steps=env.max_steps,
                                        history_steps=settings.reward_history_steps)
            if reward_changed:
                self._validate_reward_on_replay(reward)
                self._reward_version(reward)
        except BaseException:
            if next_env is not None:
                next_env.close()
            raise
        return {"candidate": candidate, "reward_changed": reward_changed, "env": next_env,
                "algorithm_changes": algorithm_changes,
                "changes": {path: value for path, value in changes.items()},
                "summary": [describe_change(path, value) for path, value in sorted(changes.items())]}

    def _apply_config_command(self, command):
        try:
            validate_runtime_command(command, run_id=self.run_id, current_revision=self.runtime_revision,
                                     session_id=self.control_session_id, algorithm=self.config.algorithm)
            plan = self._prepare_config_change(command["config"])
        except (ValueError, TypeError, KeyError) as error:
            raise RuntimeUpdateRejected(str(error)) from error
        changes, next_env = plan["changes"], plan["env"]
        if next_env is not None:
            # Episode and success settings, plant changes or randomization of the active stage changed:
            # continue in a rebuilt environment. Replay is kept (its transitions remain valid physics);
            # partial episodes restart, and gate progress restarts because success may mean something else.
            self.maybe_log(force=True)
            previous = self.env
            self.env, self.current = next_env, next_env.reset()
            if self.protection is not None:
                self.protection.environment_reset()
            if self.restarts is not None:
                self.restarts.attach(self.env, partial_episodes_discarded=True)
            self.reward_history_refill_steps = 0
            self.random_actions.reset()
            self.state.passed_checks = 0
            self.state.stage_passed = False
            previous.close()
        optimization = {path: value for path, value in changes.items()
                        if path.startswith(self.config.algorithm + ".") or path == "training.updates_per_batch"}
        applied = self._commit_runtime_update(plan["candidate"], optimization, plan["algorithm_changes"],
                                              plan["reward_changed"], command["command_id"])
        if "training.snapshot_every" in changes:
            self.next_snapshot = self.transitions + self.config.training.snapshot_every
        if "training.checkpoint_every" in changes:
            self.next_checkpoint = self.transitions + self.config.training.checkpoint_every
        applied["config"] = {"changes": plan["summary"], "environment_rebuilt": next_env is not None}
        self._event("config_live_change", command_id=command["command_id"], changes=plan["summary"],
                    environment_rebuilt=next_env is not None, reward_changed=plan["reward_changed"])
        print(f"Live configuration change at {self.transitions:,} transitions: " + "; ".join(plan["summary"])
              + (" (environment rebuilt, partial episodes restarted)" if next_env is not None else ""), flush=True)
        return applied

    def _apply_runtime_command(self, command):
        if command.get("config") is not None:
            return self._apply_config_command(command)
        if command.get("schedule") is not None:
            return self._apply_schedule_command(command)
        try:
            candidate, optimization, algorithm_changes, reward_changed = self._prepare_runtime_command(command)
        except (ValueError, TypeError, KeyError) as error:
            raise RuntimeUpdateRejected(str(error)) from error
        return self._commit_runtime_update(candidate, optimization, algorithm_changes, reward_changed,
                                           command["command_id"])

    def _commit_runtime_update(self, candidate, optimization, algorithm_changes, reward_changed, command_id):
        # Once commit begins an unexpected I/O/framework failure is a run error,
        # never a misleading 'rejected; unchanged' acknowledgement. The runner
        # error handler saves its recoverable state and surfaces that failure.
        self.maybe_log(force=True)
        old_reward_revision = self.config.reward.revision
        reward = candidate.reward
        pending_before = self.agent.pending_samples if self.config.on_policy else 0
        if algorithm_changes:
            self.agent.apply_runtime_settings(algorithm_changes)
        if reward_changed and self.config.on_policy:
            self.agent.reset_replay()
        self.config = candidate
        self.runtime_revision += 1
        if reward_changed:
            self.agent.set_reward_config(reward, self.active_simulator, self.active_environment_settings.history_length,
                                         history_steps=self.active_environment_settings.reward_history_steps)
            self.env.set_reward_config(reward)
            # A partly collected episode cannot have one return under two reward
            # definitions. Off-policy replay is retained; begin fresh totals.
            self.current = self.env.reset()
            if self.restarts is not None:
                # A changed reward revision changes task identity; old entries clear.
                self.restarts.attach(self.env, partial_episodes_discarded=True)
            self.reward_history_refill_steps = 0
            self.random_actions.reset()
            self.state.passed_checks = 0
            self.state.stage_passed = False
            self.state.complete = False
            self.qualified_actor = None
            self.stage_best_score = None
            if self.adaptive is None:
                self.best_checkpoint_pair = None
            self.last_losses = {}
            if self.adaptive is None:
                self._reset_multiobjective()
            elif self.episode_costs is not None:
                self.episode_costs.zero_()
            self._reward_version(reward, write=True)
            # Keep old named results available, but no longer label a score
            # under the previous objective as the best current-reward policy.
            names = ("best", f"best_stage_{self.state.stage_index:02d}", "qualified",
                     f"qualified_stage_{self.state.stage_index:02d}", "complete")
            for name in (() if self.adaptive is not None else names):
                pointer = self.output / "snapshots" / f"{name}.json"
                if pointer.is_file():
                    archived = pointer.with_name(f"{name}_reward_{old_reward_revision:06d}.json")
                    replace_file(pointer, archived)
            for name in (() if self.adaptive is not None else ("latest", f"best_stage_{self.state.stage_index:02d}")):
                pointer = self.output / "best" / f"{name}.json"
                if pointer.is_file():
                    replace_file(pointer, pointer.with_name(f"{name}_reward_{old_reward_revision:06d}.json"))
        # An in-flight validation was made before this edit. It remains an
        # inspectable historical test but cannot drive the new scheduler/gate.
        if self.pending_gate is not None:
            self._event("evaluation_superseded", request_id=self.pending_gate["request"]["request_id"],
                        reason="live settings changed")
            discard_evaluation_candidate(self.output, self.pending_gate["snapshot"])
        self.pending_gate = None
        if self.adaptive is not None:
            self.adaptive.cancel_pending_evaluation("live settings changed")
        self.latest_evaluation = None
        self.last_gate_updates = self.agent.gradient_updates
        self.last_gate_actor_updates = self.agent.actor_updates
        schedule_event = self.lr_schedule.reconfigure(self.config.algorithm_config,
            reason="reward updated" if reward_changed else "optimization updated")
        save_config(self.output / "config.json", self.config)
        save_config(self.output / "config.yaml", self.config)
        self.metadata.update(config_hash=config_hash(self.config), runtime_revision=self.runtime_revision,
                             reward_revision=reward.revision, reward_hash=reward.digest,
                             training_plan=training_plan(self.config, self.state.stage_index))
        write_json_atomic(self.output / "metadata.json", self.metadata)
        self._snapshot("runtime_update")
        applied = {
            "optimization": self._runtime_status()["optimization"], "reward": reward.to_dict(),
            "reward_hash": reward.digest, "config_hash": config_hash(self.config),
            "replay_transitions_retained": len(self.agent.replay),
            "pending_rollout_samples_discarded": (pending_before - self.agent.pending_samples if self.config.on_policy else 0),
            "algorithm": self.config.algorithm,
            "partial_episodes_reset": reward_changed, "schedule": schedule_event,
        }
        self._event("runtime_update_applied", command_id=command_id,
                    runtime_revision=self.runtime_revision, reward_revision=reward.revision,
                    optimization_changes=optimization, reward_changed=reward_changed)
        return applied

    def _poll_runtime_commands(self, force=False):
        now = time.perf_counter()
        if not force and now - self.last_control_poll < 0.2:
            return
        self.last_control_poll = now
        for _, command in pending_runtime_commands(self.output):
            try:
                applied = self._apply_runtime_command(command)
            except RuntimeUpdateRejected as error:
                self.last_runtime_command = acknowledge_runtime_command(
                    self.output, command, status="rejected", revision=self.runtime_revision,
                    transitions=self.transitions, gradient_updates=self.agent.gradient_updates,
                    error=str(error))
                self._event("runtime_update_rejected", command_id=command["command_id"], reason=str(error))
                print(f"[{_utc()}] Live edit rejected at step {self.transitions:,}: {error}", flush=True)
            else:
                self.last_runtime_command = acknowledge_runtime_command(
                    self.output, command, status="applied", revision=self.runtime_revision,
                    transitions=self.transitions, gradient_updates=self.agent.gradient_updates, applied=applied)
                print(f"[{_utc()}] Live edit applied at step {self.transitions:,}, "
                      f"update {self.agent.gradient_updates:,}; settings revision {self.runtime_revision}, "
                      f"reward revision {self.config.reward.revision}.", flush=True)
            self.write_status("training")

    def _restore_best_history(self, loaded):
        """Carry a verified winning pair into a resumed branch when available.

        A standalone full checkpoint still restores all training tensors. If
        its evaluation manifest is absent, do not invent a best score or keep
        stale absolute paths from the machine on which it was captured.
        """
        if loaded is None:
            return
        binding = loaded.get("evaluation_candidate") or {}
        self.resume_source_snapshot_id = binding.get("snapshot_id")
        candidates = []
        if (self.resume_source_snapshot_id and self.resume.parent.name == "best" and
                self.resume.parent.parent.name == "checkpoints"):
            source_root = self.resume.parent.parent.parent
            source = source_root / "best" / f"{self.resume_source_snapshot_id}.json"
            if source.is_file():
                manifest = read_json(source)
                relative = Path(manifest.get("training", {}).get("path", ""))
                if not relative.is_absolute() and (source_root / relative).resolve() == self.resume:
                    candidates.append(source)
        previous = loaded.get("best_checkpoint_pair") or {}
        relative = previous.get("relative_manifest_path")
        if relative and not Path(relative).is_absolute() and ".." not in Path(relative).parts:
            candidates.append(self.output / relative)
            # A normal checkpoint lives directly in <run>/checkpoints/.
            if self.resume.parent.name == "checkpoints":
                candidates.append(self.resume.parent.parent / relative)
        if previous.get("manifest_path"):
            candidates.append(Path(previous["manifest_path"]))
        self.best_checkpoint_pair = None
        self.stage_best_score = None
        self.adaptive_best_score = None
        for source in candidates:
            if not source.is_file():
                continue
            pair = import_best_pair(source, self.output)
            identity = pair["identity"]
            self.best_checkpoint_pair = pair
            self.best_history_restored = True
            if self.adaptive is not None:
                from .adaptive_context import benchmark_fingerprint
                report = read_json(Path(pair["manifest_path"])).get("evaluation_summary", {})
                self.adaptive_best_score = (pair.get("score") if report.get("benchmark_fingerprint") ==
                                            benchmark_fingerprint(self.config) else None)
            if (identity.get("stage_index") == self.state.stage_index and
                    identity.get("reward_hash") == self.config.reward.digest and
                    identity.get("active_dynamics") == self.active_dynamics):
                self.stage_best_score = pair.get("score")
            return

    def initialize(self):
        torch.set_num_threads(self.config.training.torch_threads)
        torch.manual_seed(self.config.training.seed)
        loaded = None
        if self.resume is not None:
            loaded = load_training_checkpoint(self.resume, self.device)
            original = ResearchConfig.from_dict(loaded["config"])
            if _semantics(original) != _semantics(self.config):
                raise ValueError("Resume requires the saved algorithm, algorithm settings, target physics, observations and curriculum")
            self.run_id = loaded["run_id"]
            self.transitions = self.initial_transitions = int(loaded["transitions"])
            self.state = restore_progress(loaded["curriculum_state"], self.config)
            if self.adaptive is not None:
                self.adaptive.load_state_dict(loaded.get("adaptive_curriculum_state"))
                self.adaptive_best_score = loaded.get("adaptive_best_score")
                if self.adaptive.last_change_transition > self.transitions:
                    raise ValueError("Adaptive range changes are ahead of this checkpoint")
            self.stage_simulated_seconds_before = float(loaded.get("stage_simulated_seconds_before", 0.0))
            self.initial_simulated_seconds = float(loaded.get("total_simulated_seconds", self.transitions * self.active_simulator.control_dt))
            self.last_gate_updates = int(loaded["last_gate_updates"])
            self.last_gate_actor_updates = int(loaded.get("last_gate_actor_updates", self.last_gate_updates))
            self.warmup_until = int(loaded["warmup_until"])
            self.policy_refill = bool(loaded["policy_refill"])
            self.next_eval_seed = int(loaded["next_eval_seed"])
            self.latest_evaluation = loaded.get("latest_evaluation")
            self.qualified_actor = loaded.get("qualified_actor")
            self.stage_best_score = loaded.get("stage_best_score")
            self.best_checkpoint_pair = loaded.get("best_checkpoint_pair")
            if self.multiobjective is not None:
                self.multiobjective = MultiobjectiveProgress.from_dict(loaded.get("multiobjective_progress"), self.config.multiobjective)
                self.feasible_actor = loaded.get("feasible_actor")
                if self.multiobjective.best_feasible and self.feasible_actor is None:
                    raise ValueError("The multiobjective checkpoint is missing its feasible actor")
            self.runtime_revision = int(loaded.get("runtime_revision", 0))
            self.last_runtime_command = loaded.get("last_runtime_command")
            self.wall_seconds_before = float(loaded.get("wall_seconds", 0.0))
            self.completed_episodes.fill_(int(loaded.get("completed_episodes", 0)))
            self.last_checkpoint_id = loaded["checkpoint_id"]
            self.last_checkpoint_path = str(self.resume)
            if self.state.stage_started_step > self.transitions:
                raise ValueError("Curriculum stage starts after the selected checkpoint")
            train_seeds = range(self.config.training.seed,
                                self.config.training.seed + self.config.training.num_envs)
            if any(seed in train_seeds for seed in self.state.used_seeds):
                raise ValueError("Resumed training seeds overlap previously used validation seeds")

        artifacts = ("config.json", "config.yaml", "status.json", "metadata.json", "metrics.csv", "snapshots", "checkpoints")
        previous_status = None
        if any((self.output / name).exists() for name in artifacts):
            status_path = self.output / "status.json"
            if loaded is None or not status_path.is_file():
                raise FileExistsError("Output contains an existing run; use a new directory or resume its latest checkpoint")
            old = read_json(status_path)
            if (old.get("run_id") != self.run_id or old.get("transitions") != self.transitions or
                    old.get("last_checkpoint_id") != self.last_checkpoint_id):
                raise ValueError("Output contains newer or different progress; resume this checkpoint into a new directory")
            previous_status = old
        self.output.mkdir(parents=True, exist_ok=True)
        lock_path = self.output / "LEARNER_LOCK.json"
        token = uuid.uuid4().hex
        try:
            descriptor = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError as error:
            raise RuntimeError("This run has a learner lock. Do not launch two learners into one directory. "
                               "If an earlier process crashed, resume its checkpoint into a new output directory.") from error
        self.lock_token = token
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump({"token": token, "pid": os.getpid(), "created_utc": _utc()}, handle)
        # Check again under the exclusive lock in case another learner finished
        # between the first output guard and this process acquiring ownership.
        if previous_status is not None:
            current_status = read_json(self.output / "status.json")
            if (current_status.get("transitions") != previous_status.get("transitions") or
                    current_status.get("last_checkpoint_id") != previous_status.get("last_checkpoint_id")):
                raise RuntimeError("Run progress changed while acquiring its learner lock; use the newest checkpoint")
            if (self.managed_stop and self.resume is not None and
                    previous_status.get("status") in ("stopped", "budget_exhausted", "complete", "error")):
                lease = getattr(self, "run_lease", None)
                if lease is None:
                    self.stop_path.unlink(missing_ok=True)
                else:
                    lease.clear_stale_stop(self.stop_path)
        self.agent = create_agent(self.config.observation_dim, self.config,
                                  self.learner_device, seed=self.config.training.seed)
        if self.learner_device != self.device:
            # Collection acts on the simulator's device with a copy of the
            # actor, refreshed from the learner once per rollout.
            from .algorithms import actor_from_spec
            self.collection_actor = actor_from_spec(self.agent.spec, self.device)
        self.random_actions = HeldRandomActions(
            self.config.training.num_envs, hold_steps=self.config.training.random_action_hold_steps,
            device=self.device)
        self.env = self._make_env()
        self.current = self.env.reset()
        if loaded is not None:
            self.replay_restored = self.agent.load_state_dict(loaded["agent"])
            if self.replay_restored and len(self.agent.replay):
                keys = self.agent.replay.storage.get(slice(0, 1)).keys(True, True)
                required = (("next", "reward_observation"), ("next", "reward_revision"), ("next", "step_count"),
                            ("next", "reward_history"), ("next", "reward_history_valid"))
                stored = self.agent.replay.storage.get(slice(0, 1))
                reference_width = (stored.get(("next", "reward_reference")).shape[-1]
                                   if ("next", "reward_reference") in keys else None)
                if (reference_width is not None and "reward_reference" in self.current.keys()
                        and reference_width != self.current["reward_reference"].shape[-1]):
                    # Tracking replay recorded before newer tracking reward columns existed.
                    self.agent.reset_replay()
                    self.replay_restored = False
                    self.replay_migration_reason = ("Tracking replay lacks newer tracking reward columns "
                                                    "(in_x ... in_phi_dot, targets_reached, first_x ... "
                                                    "first_phi_dot, delta_x ... delta_phi_dot); "
                                                    "refilling replay with the restored policy")
                    print(self.replay_migration_reason, flush=True)
                elif any(key not in keys for key in required):
                    # v3.1/v3.2 did not record the raw reward inputs or episode
                    # sample index. Preserve the trained networks and optimizers,
                    # refill only this legacy buffer with correctly tagged data.
                    self.agent.reset_replay()
                    self.replay_restored = False
                    self.replay_migration_reason = ("Legacy replay lacks full-rate reward history/raw inputs; "
                                                    "refilling replay with the restored policy")
                    print(self.replay_migration_reason, flush=True)
            if self.last_gate_updates > self.agent.gradient_updates:
                raise ValueError("Curriculum gradient counter is ahead of the selected learner checkpoint")
            if self.last_gate_actor_updates > self.agent.actor_updates:
                raise ValueError("Curriculum actor-update counter is ahead of the selected learner checkpoint")
            source_training = original.training
            if (source_training.num_envs == self.config.training.num_envs and
                    source_training.dtype == self.config.training.dtype and
                    source_training.seed == self.config.training.seed and
                    "environment_state" in loaded):
                self.env.load_simulation_state_dict(loaded["environment_state"])
                self.current = self.env._output()
                self.environment_restored = True
                if loaded["environment_state"].get("version") == 1:
                    self.reward_history_refill_steps = self.env.reward_history_steps
                else:
                    self.reward_history_refill_steps = loaded.get("reward_history_refill_steps", 0)
                    if (isinstance(self.reward_history_refill_steps, bool) or
                            not isinstance(self.reward_history_refill_steps, int) or
                            not 0 <= self.reward_history_refill_steps <= self.env.reward_history_steps):
                        raise ValueError("Invalid saved reward-history refill count")
                if self.reward_history_refill_steps:
                    print(f"Preserving restored simulator state; skipping replay capture for "
                          f"{self.reward_history_refill_steps} control samples per environment "
                          "while full-rate reward history fills.", flush=True)
                if "random_action_state" in loaded:
                    self.random_actions.load_state_dict(loaded["random_action_state"])
                elif self.config.training.random_action_hold_steps != 1:
                    raise ValueError("Held-action warmup state is missing from the learner checkpoint")
            if not self.replay_restored and not self.config.on_policy:
                count = (self.config.training.learning_starts if self.state.stage_index == 0
                         else self.gate_config.transition_warmup)
                self.warmup_until = self.transitions + count
                self.policy_refill = self.agent.gradient_updates > 0
            if "torch_rng_state" in loaded:
                torch.set_rng_state(loaded["torch_rng_state"].cpu())
            if self._uses_cuda() and loaded.get("cuda_rng_states"):
                saved = loaded["cuda_rng_states"]
                if len(saved) == torch.cuda.device_count():
                    torch.cuda.set_rng_state_all([item.cpu() for item in saved])
            # Pending results belong to an earlier process segment. Re-evaluate
            # with a new request and fresh seeds, never borrow a newer status.
            self.pending_gate = None
            if self.adaptive is not None:
                # An old process request is retained in the cancellation ledger.
                # Reissue from this branch's actor, never consume later-file state.
                self.adaptive.cancel_pending_evaluation("resumed learner segment; request will be reissued")
        if self.config.on_policy and loaded is not None and not self.environment_restored:
            self.agent.reset_replay()
            self.replay_restored = False
        if self.config.state_restarts.enabled:
            # Instantiated after the simulator so archived entries validate
            # against its active state and current ranges.
            self.restarts = StateRestartRuntime(self.config.state_restarts, self.env,
                                                training_seed=self.config.training.seed,
                                                device=self.device, transitions=self.transitions)
            if loaded is not None:
                saved = loaded.get("state_restart_state")
                if saved is None:
                    raise ValueError("Checkpoint lacks state-restart state; it was not saved by a restart-enabled run")
                self.restarts.load_state_dict(saved, self.env, environment_restored=self.environment_restored)
        elif loaded is not None and loaded.get("state_restart_state") is not None:
            raise ValueError("Checkpoint contains state-restart state but state_restarts is disabled")
        if self.multiobjective is not None:
            if loaded is not None and self.environment_restored:
                costs = loaded.get("multiobjective_episode_costs")
                if (not isinstance(costs, torch.Tensor) or costs.shape != self.episode_costs.shape or
                        not torch.isfinite(costs).all() or (costs < 0).any()):
                    raise ValueError("Invalid multiobjective partial-episode costs in checkpoint")
                self.episode_costs.copy_(costs.to(self.episode_costs))
            self.agent.set_objective_phase(self.multiobjective.phase, self.multiobjective.protected_cost_limits)
        if self.config.on_policy:
            self.warmup_until = self.transitions
        self.lr_schedule = StageLearningRateSchedule(self.agent, self.config.algorithm_config, self.state.stage_index)
        if loaded is not None:
            if "learning_rate_schedule" in loaded:
                self.lr_schedule.load_state_dict(loaded["learning_rate_schedule"])
            elif self.config.algorithm_config.lr_schedule != "constant":
                raise ValueError("Adaptive learning-rate state is missing from the learner checkpoint")
        self.agent.set_reward_config(self.config.reward, self.active_simulator,
                                     self.active_environment_settings.history_length,
                                     history_steps=self.active_environment_settings.reward_history_steps)
        self.publisher = AsyncSnapshotPublisher(self.output)
        self.checkpoint_writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="learner-checkpoint")
        self.log = _RunLog(self.output, self.config, self.run_id)
        if self.config.policy_protection.enabled:
            from .protection import PolicyProtection
            self.protection = PolicyProtection(self)
            if loaded is not None:
                self.protection.load_state_dict(loaded.get("policy_protection_state"))
        self._restore_best_history(loaded)
        self._restore_multiobjective_history()
        save_config(self.output / "config.yaml", self.config)
        save_config(self.output / "config.json", self.config)
        self._reward_version(self.config.reward, write=True)
        self.next_snapshot = self.transitions + self.config.training.snapshot_every
        self.next_checkpoint = self.transitions + self.config.training.checkpoint_every
        self.last_log_steps = self.transitions
        self.last_log_updates = self.agent.gradient_updates
        self.last_log_optimized_samples = getattr(self.agent, "samples_optimized_total", 0)
        self.accumulators = torch.zeros(11, device=self.device, dtype=torch.float64)
        versions = {}
        for package in ("torch", "torchrl", "tensordict", "tensorboard"):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = "not installed"
        self.metadata = {
            "schema_version": 1, "run_id": self.run_id, "started_utc": _utc(),
            "process_id": os.getpid(),
            "algorithm": self.config.algorithm, "device": str(self.device),
            **({"learner_device": str(self.learner_device)} if self.learner_device != self.device else {}),
            "versions": versions,
            "config_hash": config_hash(self.config), "initial_transitions": self.transitions,
            "requested_additional_transitions": self.config.training.total_transitions,
            "replay_restored": self.replay_restored, "environment_restored": self.environment_restored,
            "replay_migration_reason": self.replay_migration_reason,
            "resume": None if self.resume is None else str(self.resume),
            "resume_source_snapshot_id": self.resume_source_snapshot_id,
            "best_history_restored": self.best_history_restored,
            "counter_note": "Transitions count all vector rows; the budget can round up by fewer than num_envs transitions.",
            "replay_estimated_bytes": (None if self.config.on_policy else self.config.algorithm_config.replay_capacity * (2 * self.config.observation_dim * 4 + 4 + 4 + 3 + 24)),
            "experience_mode": "on-policy rollout" if self.config.on_policy else "off-policy replay",
            "training_plan": training_plan(self.config, self.state.stage_index),
            "active_dynamics": self.active_dynamics,
        }
        if self.multiobjective is not None:
            self.metadata["multiobjective"] = self.config.multiobjective.to_dict()
        if self.adaptive is not None:
            from .adaptive_context import benchmark_fingerprint
            self.metadata["adaptive"] = self.adaptive.status(self.transitions)
            self.metadata["benchmark_fingerprint"] = benchmark_fingerprint(self.config)
        lease = getattr(self, "run_lease", None)
        if lease is not None:
            self.metadata["run_manager"] = {"root": str(lease.registry.root), "entry_id": lease.token}
        write_json_atomic(self.output / "metadata.json", self.metadata)
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                self.previous_signals[sig] = signal.signal(sig, self._signal_stop)
        if loaded is not None and self.qualified_actor is not None:
            qualified = self.qualified_actor
            # A full checkpoint is independently portable. Re-publish the same
            # qualified weights under their original configuration/provenance.
            old_meta = qualified["metadata"]
            existing = self.output / "snapshots" / (old_meta["checkpoint_id"] + ".pt")
            if existing.is_file():
                _, meta, _ = load_actor_payload(existing, device="cpu")
            else:
                meta = publish_actor_snapshot(self.output, qualified["actor_state_dict"], qualified["actor_spec"],
                                              qualified["config"], old_meta,
                                              name=old_meta["checkpoint_id"])
            qualified["metadata"] = meta
            publish_pointer(self.output, f"qualified_stage_{int(old_meta['stage_index']):02d}", meta)
            if self.state.complete:
                publish_pointer(self.output, "complete", meta)
        self._snapshot("viewer")
        self.write_status("complete" if self.curriculum_complete and self.stop_on_qualification else "training", required=True)
        if (self.config.evaluation.auto_start and not (self.curriculum_complete and self.stop_on_qualification)
                and not self._poll_stop()):
            from .evaluator import start_evaluator
            self.evaluator = start_evaluator(self.output, self.config.evaluation.device)
        self.initialized = True
        learner_note = "" if self.learner_device == self.device else f" (learner on {self.learner_device})"
        graph = getattr(self.agent, "cuda_graph_status", None)
        if graph is not None:
            learner_note += ", CUDA graph updates"
        print(f"{self.config.algorithm.upper()}: {self.config.training.num_envs} environments on {self.device}"
              f"{learner_note}; "
              f"{self.active_dynamics['name']}, stage {self.state.stage_index + 1}. "
              "Evaluation uses independent actor snapshots while learning continues.", flush=True)
        plan = self.metadata["training_plan"]
        print(f"Budget at the current stage's rate per environment: {plan['additional_budget_seconds_per_env']:.3f} simulated s; "
              f"random warmup {plan['nominal_random_warmup_seconds_per_env']:.3f} s; "
              f"command hold {plan['random_action_hold_seconds'] * 1000:.1f} ms. "
              f"planned optimizer updates/new transition={plan['critic_updates_per_new_transition']:.6g}; "
              f"sampled rows/new transition={plan['sampled_rows_per_new_transition']:.6g}.", flush=True)

    def _snapshot(self, purpose: str):
        identifier = f"actor_{self.transitions:012d}_{uuid.uuid4().hex[:12]}"
        metadata = {"run_id": self.run_id, "algorithm": self.config.algorithm, "stage_index": self.state.stage_index,
                    "friction_scale": self.scale, "transitions": self.transitions,
                    "gradient_updates": self.agent.gradient_updates,
                    "actor_updates": self.agent.actor_updates, "created_utc": _utc(),
                    "purpose": purpose, "runtime_revision": self.runtime_revision,
                    "reward_revision": self.config.reward.revision, "reward_hash": self.config.reward.digest,
                    "active_dynamics": self.active_dynamics,
                    **self._time_fields()}
        if self.multiobjective is not None:
            metadata["multiobjective_phase"] = self.multiobjective.phase
            metadata["multiobjective_spec_hash"] = self.config.multiobjective.digest
            metadata["protected_cost_limits"] = dict(self.multiobjective.protected_cost_limits)
        if self.adaptive is not None:
            metadata["adaptive_range"] = self.adaptive.range_snapshot()
        if purpose == "adaptive":
            from .adaptive_context import benchmark_fingerprint
            metadata["adaptive_plan"] = self.adaptive.evaluation_plan(identifier, self.transitions, uuid.uuid4().hex)
            metadata["evaluation_seeds"] = metadata["adaptive_plan"]["benchmark"]["seeds"]
            metadata["benchmark_fingerprint"] = benchmark_fingerprint(self.config)
        if purpose == "gate":
            # Reserve test seeds before freezing the full learner, so resuming
            # the winning checkpoint cannot recycle the winner's test batch.
            metadata["evaluation_seeds"] = self._validation_seeds()
        actor_future = self.publisher.submit(self.agent.actor.state_dict(), self.agent.spec,
                                             self.config, metadata, name=identifier)
        future = actor_future
        if purpose in ("gate", "adaptive", "protection"):
            # Freeze the entire learner at the same boundary as the actor.
            # Evaluation is asynchronous: using the learner at result-arrival
            # time would pair the winner with unrelated optimizer/replay state.
            payload = clone_tensor_state(self._checkpoint_payload(
                uuid.uuid4().hex, include_replay=self.config.training.best_checkpoint_include_replay))
            payload["evaluation_context"] = {
                key: metadata[key] for key in ("stage_index", "friction_scale", "active_dynamics")}
            ready = self._record_ready_events()
            def write_candidate():
                for event in ready:
                    event.synchronize()
                return publish_evaluation_candidate(self.output, actor_future.result(), payload)
            future = self.checkpoint_writer.submit(write_candidate)
        self.publications.append((future, purpose))
        return future

    def _validation_seeds(self):
        count = self.gate_config.validation_episodes if self.gate_config.enabled else self.config.evaluation.episodes
        training = range(self.config.training.seed,
                         self.config.training.seed + self.config.training.num_envs)
        used = set(self.state.used_seeds)
        result = []
        while len(result) < count:
            seed = self.next_eval_seed
            self.next_eval_seed += 1
            if seed not in training and seed not in used:
                result.append(seed)
        return result

    def _publish_gate_request(self, snapshot):
        if self.adaptive is not None:
            from .adaptive_runtime import publish_adaptive_request
            return publish_adaptive_request(self, snapshot)
        request_id = uuid.uuid4().hex
        request = {
            "schema_version": 1, "request_id": request_id, "run_id": self.run_id,
            "snapshot_id": snapshot["checkpoint_id"], "snapshot_path": snapshot["checkpoint_path"],
            "config_hash": snapshot["config_hash"], "stage_index": snapshot["stage_index"],
            "friction_scale": snapshot["friction_scale"],
            "snapshot_transitions": snapshot["transitions"], "snapshot_updates": snapshot["gradient_updates"],
            "snapshot_actor_updates": snapshot["actor_updates"],
            "runtime_revision": snapshot.get("runtime_revision", 0),
            "reward_revision": snapshot.get("reward_revision", 0),
            "reward_hash": snapshot.get("reward_hash"),
            "active_dynamics": snapshot["active_dynamics"],
            "seeds": snapshot["evaluation_seeds"], "episode_seconds": self.active_environment_settings.episode_seconds,
            "output_dir": str(self.output / "evaluation" / "episodes" / request_id),
        }
        if self.restarts is not None:
            request["training_uses_state_restarts"] = True
        self.pending_gate = {"request": request, "snapshot": snapshot}
        write_json_atomic(self.output / "evaluation" / "requests" / (request_id + ".json"), request)
        self._event("evaluation_requested", request_id=request_id, snapshot_id=snapshot["checkpoint_id"],
                    snapshot_transitions=snapshot["transitions"])
        print(f"Independent evaluation requested at {snapshot['transitions']:,} transitions, "
              f"stage {self.state.stage_index + 1}, friction {self.friction_description} of configured coefficients. Learner continues.", flush=True)

    def _poll_publications(self, wait=False):
        remaining = []
        for future, purpose in self.publications:
            if not wait and not future.done():
                remaining.append((future, purpose))
                continue
            snapshot = future.result()
            # Full candidate writes can finish after a newer small viewer
            # snapshot. Keep the visible newest actor monotonic in this case.
            def publication_order(item):
                return (item.get("transitions", 0), item.get("runtime_revision", 0),
                        item.get("gradient_updates", 0), item.get("created_utc", ""))
            if (self.latest_snapshot is None or
                    publication_order(snapshot) >= publication_order(self.latest_snapshot)):
                self.latest_snapshot = snapshot
            if purpose in ("gate", "adaptive"):
                if (snapshot["stage_index"] == self.state.stage_index and
                        snapshot["friction_scale"] == self.scale and
                        not (self.curriculum_complete and self.stop_on_qualification) and
                        snapshot.get("runtime_revision", 0) == self.runtime_revision and
                        snapshot.get("reward_hash") == self.config.reward.digest):
                    self._publish_gate_request(snapshot)
                else:
                    discard_evaluation_candidate(self.output, snapshot)
            elif purpose == "protection":
                if self.protection is not None and snapshot.get("runtime_revision", 0) == self.runtime_revision:
                    self.protection.published(snapshot)
                else:
                    discard_evaluation_candidate(self.output, snapshot)
        self.publications = remaining
        if self.pending_checkpoint is not None:
            future, identifier = self.pending_checkpoint
            if wait or future.done():
                self.pending_checkpoint = None
                try:
                    path = future.result()
                except Exception as error:
                    # A periodic checkpoint is replaced atomically: the previous
                    # complete one is still on disk. A full disk must not kill
                    # the learner; warn and retry at the next interval.
                    if not is_disk_full(error):
                        raise
                    self._event("checkpoint_write_failed", reason="disk_full",
                                error=f"{type(error).__name__}: {error}",
                                kept_checkpoint=self.last_checkpoint_path)
                    print(f"[disk warning] Periodic checkpoint at step {self.transitions:,} was NOT saved: "
                          f"the disk is full. The previous checkpoint "
                          f"({self.last_checkpoint_path or 'none'}) is intact; training continues and "
                          f"the next checkpoint retries. Free disk space soon.", flush=True)
                else:
                    self.last_checkpoint_path = str(path)
                    self.last_checkpoint_id = identifier

    def _gate_publication_pending(self):
        return any(purpose in ("gate", "adaptive") for _, purpose in self.publications)

    def _request_if_due(self):
        if (self.pending_gate is not None or self._gate_publication_pending() or
                (self.curriculum_complete and self.stop_on_qualification)):
            return
        if self.agent.gradient_updates <= self.last_gate_updates:
            return
        if self.agent.actor_updates <= self.last_gate_actor_updates:
            return
        if self.adaptive is not None:
            if self.adaptive.due(self.transitions):
                self._snapshot("adaptive")
            return
        if self.gate_config.enabled and not self.state.complete:
            due = self.state.due(self.transitions, self.gate_config)
        else:
            previous = 0 if self.latest_evaluation is None else self.latest_evaluation["snapshot_transitions"]
            interval = self.gate_config.eval_every if self.gate_config.enabled else self.config.training.snapshot_every
            due = self.transitions >= previous + interval
        if due:
            self._snapshot("gate")

    def _poll_gate(self):
        if self.adaptive is not None:
            from .adaptive_runtime import poll_adaptive_result
            return poll_adaptive_result(self)
        if self.pending_gate is None:
            return
        request, snapshot = self.pending_gate["request"], self.pending_gate["snapshot"]
        path = self.output / "evaluation" / "results" / (request["request_id"] + ".json")
        if not path.is_file():
            return
        result = read_json(path)
        matched, reason = gate_result_matches(
            result, request, stage_index=self.state.stage_index, friction_scale=self.scale,
            current_transitions=self.transitions, current_updates=self.agent.gradient_updates,
            last_gate_updates=self.last_gate_updates,
            current_actor_updates=self.agent.actor_updates,
            last_gate_actor_updates=self.last_gate_actor_updates,
            runtime_revision=self.runtime_revision, reward_hash=self.config.reward.digest,
        )
        if not matched:
            self._event("evaluation_rejected", request_id=request["request_id"], reason=reason,
                        worker_status=result.get("status"), worker_error=result.get("error"))
            self.pending_gate = None
            discard_evaluation_candidate(self.output, snapshot)
            # Worker errors must be surfaced rather than silently flooding it
            # with repeated requests or counting a partial batch.
            if result.get("status") == "error" or result.get("status") == "complete":
                raise RuntimeError(f"Independent evaluation rejected: {reason}; {result.get('error', '')}")
            print(f"Evaluation not counted: {reason}.", flush=True)
            return
        summary = result["summary"]
        decision = None
        previously_passed = self.state.stage_passed
        next_state = restore_progress(self.state.to_dict(), self.config)
        boundary_rate = summary.get("boundary_violation_rate", summary["rail_hit_rate"])
        if self.gate_config.enabled and not self.state.complete:
            # The physical rails remain distinct diagnostics. Both physical
            # contact and the earlier operating guard disqualify a gate.
            gate_summary = {**summary, "rail_hit_rate": boundary_rate}
            decision = next_state.observe(gate_summary, request["snapshot_transitions"],
                                          request["request_id"], self.gate_config)
            if not decision.counted:
                raise RuntimeError(f"Independent gate summary rejected: {decision.reason}")
        next_qualified = self.qualified_actor
        newly_qualified = self.gate_config.enabled and next_state.stage_passed and not previously_passed
        if newly_qualified:
            payload, info, _ = load_actor_payload(snapshot["checkpoint_path"], self.device)
            next_qualified = {"actor_state_dict": payload["actor_state_dict"],
                              "actor_spec": payload["actor_spec"], "metadata": info,
                              "config": payload["config"]}
        objective_decision = None
        next_objectives = self.multiobjective
        next_feasible_actor = self.feasible_actor
        rate_metric = summary["mean_return"]
        if self.multiobjective is not None:
            next_objectives = MultiobjectiveProgress.from_dict(self.multiobjective.to_dict(), self.config.multiobjective)
            objective_decision = next_objectives.observe(summary.get("multiobjective"),
                transitions=request["snapshot_transitions"], evaluation_id=request["request_id"],
                curriculum_complete=next_state.complete or not self.gate_config.enabled)
            score = objective_decision.score
            improved = objective_decision.promote
            rate_metric = objective_decision.learning_rate_metric
            if improved and objective_decision.admissible:
                payload, info, _ = load_actor_payload(snapshot["checkpoint_path"], self.device)
                next_feasible_actor = {"actor_state_dict": payload["actor_state_dict"],
                    "actor_spec": payload["actor_spec"], "metadata": info,
                    "config": payload["config"], "evaluation_report": summary["multiobjective"]}
        else:
            score = (summary["final_success_rate"], -boundary_rate, summary["mean_return"])
            improved = self.stage_best_score is None or score > tuple(self.stage_best_score)
        next_best = self.best_checkpoint_pair
        if improved:
            # Scores are compared only within a stage and reward revision.
            # All earlier winning pairs remain immutable, even across changes
            # in dynamics or live reward edits.
            aliases = (f"best_stage_{self.state.stage_index:02d}",
                       f"best_stage_{self.state.stage_index:02d}_reward_{self.config.reward.revision:06d}")
            if objective_decision is not None and objective_decision.admissible:
                aliases += ("best_feasible", f"best_feasible_stage_{self.state.stage_index:02d}")
            next_best = promote_best_pair(
                self.output, snapshot, summary, aliases=aliases, score=score,
                keep_recent_training=self.config.training.keep_best_training_checkpoints)
        else:
            discard_evaluation_candidate(self.output, snapshot)
        # Promotion can fail (e.g. a disk error). Do not consume a success gate
        # until both the paired checkpoint and its qualified actor are usable.
        rate_event = self.lr_schedule.observe_evaluation(
            rate_metric, stage_index=self.state.stage_index,
            snapshot_updates=request["snapshot_updates"], evaluation_id=request["request_id"])
        if not rate_event["counted"]:
            raise RuntimeError(f"Accepted evaluation was rejected by learning-rate schedule: {rate_event['reason']}")
        self.state, self.qualified_actor = next_state, next_qualified
        self.multiobjective, self.feasible_actor = next_objectives, next_feasible_actor
        self.best_checkpoint_pair = next_best
        if improved:
            self.stage_best_score = list(score)
        self.last_gate_updates = request["snapshot_updates"]
        self.last_gate_actor_updates = request.get("snapshot_actor_updates", request["snapshot_updates"])
        self.latest_evaluation = {**request, "summary": summary,
                                  "accepted_at_transitions": self.transitions}
        self.pending_gate = None
        if objective_decision is not None:
            if objective_decision.phase_changed:
                self.agent.set_objective_phase(self.multiobjective.phase, self.multiobjective.protected_cost_limits)
                self.lr_schedule.reconfigure(self.config.algorithm_config, reason="multiobjective phase changed")
                self._event("multiobjective_phase_changed", phase=self.multiobjective.phase,
                    protected_cost_limits=self.multiobjective.protected_cost_limits)
            if objective_decision.rollback or objective_decision.phase_changed:
                self._restore_feasible_actor("failed evaluation" if objective_decision.rollback else "objective phase changed")
            self._event("multiobjective_evaluation", phase=self.multiobjective.phase,
                reason=objective_decision.reason, admissible=objective_decision.admissible,
                promoted=improved, rolled_back=objective_decision.rollback,
                report=summary["multiobjective"])
        self.log.evaluation(summary, request["snapshot_transitions"])
        if improved:
            self._event("best_pair_saved", snapshot_id=request["snapshot_id"],
                        snapshot_transitions=request["snapshot_transitions"],
                        full_checkpoint=next_best["training_checkpoint_path"], score=list(score))
        if rate_event["reduced"]:
            self._event("learning_rate_reduced", **rate_event, schedule=self.lr_schedule.status())
            rates = rate_event["current_rates"]
            print(f"Learning rates reduced after an evaluation plateau: "
                  f"actor={rates['actor']:.3g}, critic={rates['critic']:.3g}, "
                  f"alpha={rates['alpha'] if rates['alpha'] is not None else 'fixed'}.", flush=True)
        row = {"snapshot_transitions": request["snapshot_transitions"],
               "accepted_at_transitions": self.transitions, "stage_index": self.state.stage_index,
               "friction_scale": self.scale, "snapshot_id": request["snapshot_id"],
               "request_id": request["request_id"], "final_success_rate": summary["final_success_rate"],
               "rail_hit_rate": summary["rail_hit_rate"], "mean_return": summary["mean_return"],
               "clearance_violation_rate": summary.get("clearance_violation_rate", 0.0),
               "boundary_violation_rate": boundary_rate,
               "minimum_clearance": summary.get("minimum_clearance"),
               "phase": self.active_dynamics["phase"], "stage_name": self.active_dynamics["name"],
               "delay_samples_min": self.active_dynamics["delay_range"][0],
               "delay_samples_max": self.active_dynamics["delay_range"][1],
               "friction_scale_min": self.active_dynamics["friction_range"][0],
               "friction_scale_max": self.active_dynamics["friction_range"][1],
               "penalty_fraction": self.active_dynamics["penalty_fraction"],
               "reward_revision": self.config.reward.revision, "utc": _utc(),
               "snapshot_simulated_seconds_per_env": request["snapshot_transitions"]
                   * self.active_simulator.control_dt / self.config.training.num_envs,
               "passed_checks": self.state.passed_checks,
               "decision": "evaluated" if decision is None else decision.action}
        if objective_decision is not None:
            mo = summary["multiobjective"]
            row.update(multiobjective_phase=self.multiobjective.phase,
                multiobjective_admissible=objective_decision.admissible,
                multiobjective_feasible_rate=mo["feasible_rate"],
                multiobjective_rollback=objective_decision.rollback,
                **{f"objective_{name}": value for name, value in mo["objective_means"].items()})
        log_path = self.output / "curriculum_evaluations.csv"
        _append_csv_record(log_path, row)
        if newly_qualified:
            publish_pointer(self.output, f"qualified_stage_{self.state.stage_index:02d}", snapshot)
            if self.state.complete:
                if self.stop_on_qualification:
                    self._restore_qualified_actor()
                publish_pointer(self.output, "complete", snapshot)
                if not self.stop_on_qualification:
                    print("All curriculum stages qualified. Continuing at the final settings "
                          "until the requested transition budget is used.", flush=True)
        self._event("evaluation_counted", **row)
        print(f"Evaluation: final success {summary['final_success_rate']:.0%}, "
              f"boundary violations {boundary_rate:.0%}, {self.active_dynamics['name']}, "
              f"checks {self.state.passed_checks}/{self.gate_config.consecutive_passes}.", flush=True)
        if objective_decision is not None:
            print(f"Multiobjective: {objective_decision.reason}; phase={self.multiobjective.phase}; "
                  f"feasible={summary['multiobjective']['feasible_rate']:.0%}; "
                  f"costs={summary['multiobjective']['objective_means']}; "
                  f"protected={self.multiobjective.protected_cost_limits}.", flush=True)

    def _restore_feasible_actor(self, reason):
        if self.feasible_actor is None or not self.multiobjective.best_feasible:
            raise RuntimeError("Cannot restore a missing feasible multiobjective incumbent")
        self.agent.actor.load_state_dict(self.feasible_actor["actor_state_dict"], strict=True)
        restored = getattr(self.agent, "on_actor_restored", None)
        if restored is not None:
            restored()
        self._event("feasible_actor_restored", reason=reason,
            snapshot_id=self.feasible_actor["metadata"]["checkpoint_id"],
            snapshot_transitions=self.feasible_actor["metadata"]["transitions"],
            critics_and_optimizers="retained")

    def _restore_multiobjective_history(self):
        if self.multiobjective is None:
            return
        # A winning full checkpoint was captured before its asynchronous
        # evaluation. Import that historical evidence without counting it as a
        # fresh qualification or altering any saved actor/optimizer tensors.
        pair = self.best_checkpoint_pair
        if pair is not None:
            manifest = read_json(pair["manifest_path"])
            report = manifest.get("evaluation_summary", {}).get("multiobjective")
            identity = pair["identity"]
            compatible = (report and report.get("spec_hash") == self.config.multiobjective.digest and
                self.multiobjective.context_hash in (None, report.get("context_hash")) and
                identity.get("stage_index") == self.state.stage_index and
                identity.get("reward_hash") == self.config.reward.digest and
                identity.get("active_dynamics") == self.active_dynamics)
            if compatible and within_objective_budgets(report, self.multiobjective.protected_cost_limits):
                current = self.multiobjective.best_report
                better = (not self.multiobjective.best_feasible or
                    (lexicographic_score(report) >= lexicographic_score(current) if self.multiobjective.phase_index < 0 else
                     report["objective_means"][self.multiobjective.phase] <= current["objective_means"][self.multiobjective.phase]))
                if better:
                    payload, meta, _ = load_actor_payload(pair["actor_path"], self.device)
                    self.multiobjective.best_report = report
                    self.multiobjective.context_hash = report["context_hash"]
                    self.feasible_actor = {"actor_state_dict": payload["actor_state_dict"],
                        "actor_spec": payload["actor_spec"], "metadata": meta,
                        "config": payload["config"], "evaluation_report": report}
                    # Recreate both aliases only from a validated exact pair.
                    import_best_pair(pair["manifest_path"], self.output, aliases=("best_feasible",))
        if self.feasible_actor is not None:
            saved = self.feasible_actor
            meta = saved["metadata"]
            existing = self.output / "snapshots" / (meta["checkpoint_id"] + ".pt")
            if existing.is_file():
                _, meta, _ = load_actor_payload(existing, device="cpu")
            else:
                meta = publish_actor_snapshot(self.output, saved["actor_state_dict"], saved["actor_spec"],
                    saved["config"], meta, name=meta["checkpoint_id"])
            saved["metadata"] = meta
            publish_pointer(self.output, "best_feasible", meta)

    def _reset_multiobjective(self):
        if self.multiobjective is None:
            return
        self.multiobjective = MultiobjectiveProgress(self.config.multiobjective, transitions=self.transitions)
        self.feasible_actor = None
        self.episode_costs.zero_()
        self.agent.set_objective_phase("feasibility", {})
        self.best_checkpoint_pair = None
        self.stage_best_score = None
        # A feasible policy for old dynamics/reward is still in immutable
        # history but cannot be presented as the current task's incumbent.
        for folder in ("snapshots", "best"):
            pointer = self.output / folder / "best_feasible.json"
            if pointer.is_file():
                replace_file(pointer, pointer.with_name(f"best_feasible_before_{self.transitions:012d}_{uuid.uuid4().hex[:8]}.json"))

    def _finish_protection(self):
        """Give an in-flight protection evaluation (and its confirmation) a bounded chance to finish."""
        self._poll_publications(wait=True)
        self.protection.poll()
        if (self.protection.pending is not None and self.evaluator is not None and not self.stop_requested
                and self.config.evaluation.final_wait_seconds > 0):
            deadline = time.perf_counter() + self.config.evaluation.final_wait_seconds
            self.write_status("final_evaluation")
            print("Waiting for the pending policy-protection evaluation before finishing.", flush=True)
            while self.protection.pending is not None and time.perf_counter() < deadline:
                self.protection.poll()
                if self.protection.pending is None or self._poll_stop() or self.evaluator.poll() is not None:
                    break
                time.sleep(0.2)
        self.protection.finish()

    def restore_learning_state(self, path, *, learning_rate_factor=1.0, reason="rollback"):
        """Policy-protection rollback: restore the complete trainable state of a full checkpoint.

        Networks, target networks, optimizer moments, entropy temperature and
        (when saved) replay come from the checkpoint. Update counters and the
        live settings stay those of this process, so gates, schedules and logs
        remain monotonic. Learning rates become the pre-rollback rates times
        ``learning_rate_factor`` and are the schedule's new baseline. The
        environment, curriculum stage and protected reservoir are unchanged.
        """
        payload = load_training_checkpoint(path, self.device)
        if payload.get("algorithm", "sac") != self.config.algorithm:
            raise ValueError("Recovery checkpoint belongs to a different algorithm")
        saved = dict(payload["agent"])
        current = self.agent.state_dict(include_replay=False)
        for key in ("schema_version", "settings", "gradient_updates", "actor_updates", "alpha_updates",
                    "target_updates"):
            if key in current:
                saved[key] = current[key]
        saved.pop("update_schedule", None)
        if "update_schedule" in current:
            saved["update_schedule"] = current["update_schedule"]
        if "target_updater" in current and "target_updater" not in saved:
            saved["target_updater"] = current["target_updater"]
        rates = self.agent.learning_rates()
        restored_replay = self.agent.load_state_dict(saved, restore_replay=True)
        optimizers = {"actor": self.agent.actor_optimizer, "critic": self.agent.critic_optimizer,
                      "alpha": getattr(self.agent, "alpha_optimizer", None)}
        for name, optimizer in optimizers.items():
            if optimizer is not None and rates.get(name):
                for group in optimizer.param_groups:
                    group["lr"] = float(rates[name]) * float(learning_rate_factor)
        self.lr_schedule.reconfigure(self.config.algorithm_config, reason=reason)
        if not restored_replay and not self.config.on_policy:
            # The checkpoint had no replay: refill with the restored actor before updating again.
            self.warmup_until = self.transitions + self.gate_config.transition_warmup
            self.policy_refill = True
        self._event("learning_state_restored", path=str(path), reason=reason,
                    checkpoint_transitions=payload.get("transitions"), replay_restored=restored_replay,
                    learning_rates=self.agent.learning_rates())
        return {"checkpoint_transitions": payload.get("transitions"), "replay_restored": restored_replay,
                "learning_rates": self.agent.learning_rates()}

    def _restore_qualified_actor(self):
        if self.qualified_actor is None:
            raise RuntimeError("A qualified stage is missing its evaluated actor")
        info = self.qualified_actor["metadata"]
        if info["stage_index"] != self.state.stage_index or info["friction_scale"] != self.scale:
            raise RuntimeError("Qualified actor belongs to a different stage")
        self.agent.actor.load_state_dict(self.qualified_actor["actor_state_dict"], strict=True)
        restored = getattr(self.agent, "on_actor_restored", None)
        if restored is not None:
            restored()
        self._event("qualified_actor_restored", snapshot_id=info["checkpoint_id"],
                    snapshot_transitions=info["transitions"], critics_and_optimizers="retained")

    def _advance(self, target=None):
        """Advance to the next stage, or (``target``) switch to an operator-chosen stage.

        A chosen stage keeps the current actor; an automatic advance restores
        the qualified actor of the passed stage.
        """
        # Flush the old objective's metrics before changing stage/reward.
        self.maybe_log(force=True)
        old_scale = self.scale
        old_context = self.active_dynamics
        simulated_seconds_before = self._time_fields()["total_simulated_seconds"]
        next_state = restore_progress(self.state.to_dict(), self.config)
        if target is None:
            next_state.advance(self.transitions, self.gate_config)
        else:
            next_state.jump(self.transitions, target, self.config.gate_for(target))
        next_config = self.config
        reward_changed = False
        if self.config.staged_curriculum.enabled or self.config.learning_schedule.enabled:
            reward = (self.config.resolved_stages[next_state.stage_index].reward
                      if self.config.learning_schedule.enabled else
                      self.config.staged_curriculum.reward_for_stage(
                          next_state.stage_index, self.config.simulator, self.config.environment.operating_clearance,
                          revision=self.config.reward.revision))
            reward = replace(reward, revision=self.config.reward.revision)
            reward_changed = reward.expression != self.config.reward.expression
            if reward_changed:
                reward = replace(reward, revision=self.config.reward.revision + 1)
                next_config = replace(self.config, reward=reward).validate()
        next_env = self._make_env(next_state.stage_index, config=next_config)
        try:
            next_current = next_env.reset()
            if target is None:
                self._restore_qualified_actor()
            self.agent.reset_replay()
        except BaseException:
            next_env.close()
            raise
        previous = self.env
        self.env, self.current, self.state = next_env, next_current, next_state
        if self.protection is not None:
            self.protection.environment_reset()
        if self.restarts is not None:
            # Compatible stages keep their archive; changed semantics clear it.
            self.restarts.attach(self.env, partial_episodes_discarded=True)
        self.reward_history_refill_steps = 0
        self.stage_simulated_seconds_before = simulated_seconds_before
        self.config = next_config
        self._reset_multiobjective()
        previous.close()
        self.runtime_revision += 1
        self.agent.set_reward_config(self.config.reward, self.active_simulator,
                                     self.active_environment_settings.history_length,
                                     history_steps=self.active_environment_settings.reward_history_steps)
        if reward_changed:
            self._reward_version(self.config.reward, write=True)
        self.random_actions.reset()
        rate_event = self.lr_schedule.start_stage(self.state.stage_index, chosen=target is not None)
        self._event("learning_rate_stage_reset", **rate_event)
        refill_transitions = (self.config.algorithm_config.rollout_steps * self.config.training.num_envs
                              if self.config.on_policy else self.gate_config.transition_warmup)
        self.warmup_until = self.transitions + (0 if self.config.on_policy else refill_transitions)
        self.policy_refill = True
        self.last_gate_updates = self.agent.gradient_updates
        self.last_gate_actor_updates = self.agent.actor_updates
        self.latest_evaluation = None
        self.stage_best_score = None
        self.last_losses = {}
        save_config(self.output / "config.json", self.config)
        save_config(self.output / "config.yaml", self.config)
        self.metadata.update(config_hash=config_hash(self.config), runtime_revision=self.runtime_revision,
                             reward_revision=self.config.reward.revision, reward_hash=self.config.reward.digest,
                             active_dynamics=self.active_dynamics,
                             training_plan=training_plan(self.config, self.state.stage_index))
        write_json_atomic(self.output / "metadata.json", self.metadata)
        self._snapshot("viewer")
        self._event("stage_selected" if target is not None else
                    "stage_advanced" if (self.config.staged_curriculum.enabled or self.config.learning_schedule.enabled) else "friction_increased",
                    previous_dynamics=old_context, previous_friction=old_scale, reward_changed=reward_changed,
                    replay_warmup=0 if self.config.on_policy else refill_transitions,
                    on_policy_rollout=refill_transitions if self.config.on_policy else None)
        retained = "value network/optimizers" if self.config.on_policy else "critics/optimizers"
        discarded = "pending rollout" if self.config.on_policy else "replay"
        print(f"Stage {self.state.stage_index + 1}: {self.active_dynamics['name']}. "
              + ("Chosen manually; kept the current actor; " if target is not None else "Restored the qualified actor; ") +
              f"retained {retained}, cleared {discarded}, and reset histories. "
              f"Collecting {refill_transitions:,} fresh actor-driven transitions.", flush=True)

    def _collect(self, budget_end):
        transitions = []
        actions = []
        if self.multiobjective is not None:
            completed_cost_sums = torch.zeros(5, dtype=torch.float64, device=self.device)
            completed_cost_count = torch.zeros((), dtype=torch.int64, device=self.device)
        acting = None
        if self.collection_actor is not None and not (self.transitions < self.warmup_until and not self.policy_refill):
            # Refresh the simulator-device actor before timing collection: the
            # copy waits for the learner's queued GPU updates, which are update
            # time, not collection time.
            acting = self._acting_actor()
        started = time.perf_counter()
        if self.device.type == "cuda":
            start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start_event.record(torch.cuda.current_stream(self.device))
        collect_steps = self.config.training.rollout_steps
        if self.config.on_policy:
            collect_steps = min(collect_steps, max(1, self.config.algorithm_config.rollout_steps - self.agent.pending_steps))
        for _ in range(collect_steps):
            if self.transitions >= budget_end:
                break
            observation = self.current["observation"].clone()
            with torch.no_grad():
                extras = {}
                if not self.config.on_policy and self.transitions < self.warmup_until and not self.policy_refill:
                    action = self.random_actions.sample()
                elif hasattr(self.agent, "collect_action"):
                    if self.collection_actor is None:
                        action, extras = self.agent.collect_action(observation)
                    else:
                        if acting is None:
                            acting = self._acting_actor()
                        action, extras = self.agent.collect_action(observation, actor=acting)
                else:
                    if acting is None:
                        acting = self._acting_actor()
                    action = actor_action(acting, observation)
                data = TensorDict({"observation": observation, "action": action},
                                  batch_size=[self.config.training.num_envs], device=self.device)
                following = self.env.step(data)["next"]
                if hasattr(self.agent, "episodes_ended"):
                    # D3PO: every new episode acts under a freshly sampled preference.
                    self.agent.episodes_ended(following["done"])
                actions.append(action)
                restarts = self.restarts
                if restarts is not None:
                    # Labels belong to the episode that produced this transition.
                    restarts.label(following)
                    episode_ended = restarts.normal_ended(following["done"])
                else:
                    episode_ended = following["done"].reshape(-1)
                if self.multiobjective is not None:
                    costs = transition_costs_torch(self.config.multiobjective,
                        step=following["step_count"], horizon_steps=self.env.max_steps,
                        dt=self.active_simulator.control_dt, state=self.env.simulator.state,
                        measurement=self.env.simulator.measurement,
                        command_voltage=action[:, 0] * self.env.simulator.voltage_limit,
                        terminated=following["terminated"], truncated=following["truncated"])
                    following["multiobjective_costs"] = costs
                    self.episode_costs += costs
                    ended = following["done"].reshape(-1)
                    feasible_rows = (self.episode_costs[:, :2] == 0.).all(-1)
                    # Duals and training feasibility use completed normal-start
                    # episodes only; archived suffixes still train the critics.
                    completed_feasible = (feasible_rows & episode_ended).sum()
                    completed_cost_sums += (self.episode_costs * episode_ended[:, None]).sum(0)
                    completed_cost_count += episode_ended.sum()
                    self.episode_costs.masked_fill_(ended[:, None], 0.)
                if self.reward_history_refill_steps:
                    self.reward_history_refill_steps -= 1
                    if not self.reward_history_refill_steps:
                        print("Full-rate reward history filled; replay capture resumes on the next sample.", flush=True)
                else:
                    transition = TensorDict({
                        "observation": observation, "action": action, **extras,
                        "next": following.select("observation", "reward", "done", "terminated", "truncated",
                                                 "reward_observation", "reward_revision", "step_count",
                                                 "reward_history", "reward_history_valid",
                                                 *(["friction_scale", "range_version"] if self.adaptive is not None else []),
                                                 *(["multiobjective_costs"] if self.multiobjective is not None else []),
                                                 *(["restart_origin", "restart_start_step", "restart_source_transition"]
                                                   if restarts is not None else []),
                                                 *(["reward_context"] if "reward_context" in following.keys() else []),
                                                 *(["reward_reference"] if "reward_reference" in following.keys() else []),
                                                 *(["reward_inputs"] if "reward_inputs" in following.keys() else [])).clone(),
                    }, batch_size=[self.config.training.num_envs], device=self.device)
                    transitions.append(transition)
                    if self.protection is not None:
                        self.protection.observe(transition, episode_ended, following["final_success"].reshape(-1))
                # With restarts, episode metrics keep their normal-start meaning.
                done = episode_ended[:, None].to(torch.float64)
                self.completed_episodes += following["done"].to(torch.int64).sum()
                if restarts is not None:
                    success = (feasible_rows if self.multiobjective is not None
                               else following["final_success"].reshape(-1))
                    restarts.account(following, success=success)
                self.accumulators += torch.stack((
                    following["reward"].sum(), done.sum(),
                    (following["episode_return"] * done).sum(),
                    (completed_feasible if self.multiobjective is not None else (following["final_success"] * done).sum()),
                    (following["rail_hit"] * done).sum(), action.square().sum(),
                    self.env.simulator.last_applied_force.square().sum(),
                    (following["clearance_violation"] * done).sum(),
                    ((following["rail_hit"] | following["clearance_violation"]) * done).sum(),
                    (action[:, 0] * self.env.simulator.voltage_limit).square().sum(),
                    (self.env.simulator.last_applied_force / self.env.simulator.parameter("force_per_volt")).square().sum(),
                )).to(torch.float64)
                if restarts is not None:
                    restarts.capture_if_due(self.env, self.transitions + self.config.training.num_envs)
                    done_mask = following["done"].reshape(-1).clone()
                self.current = self.env.reset_done(following)
                if restarts is not None and restarts.after_reset(
                        self.env, done_mask, self.transitions + self.config.training.num_envs):
                    self.current = self.env.current_output()
                self.random_actions.reset(following["done"])
            self.transitions += self.config.training.num_envs
        self.collection_seconds += time.perf_counter() - started
        if transitions:
            batch = torch.stack(transitions, dim=0)
            self.agent.extend(batch if self.config.on_policy else batch.reshape(-1))
        if self.protection is not None:
            self.protection.after_collect()
        if self.device.type == "cuda":
            end_event.record(torch.cuda.current_stream(self.device))
            self.collection_events.append((start_event, end_event))
        if actions:
            self.last_actions = torch.stack(actions, dim=0).reshape(-1, 1)
        if self.multiobjective is not None:
            # Estimate constraints from completed stochastic training episodes.
            # Evaluation drives admission/phase changes, never these multipliers.
            self.agent.update_multipliers_tensor(completed_cost_sums, completed_cost_count)
        if self.config.on_policy:
            final_partial = self.transitions >= budget_end and self.agent.pending_samples > 0
            if self.agent.can_update() or final_partial:
                self.last_losses = self.agent.update(force=final_partial)
                self.policy_refill = True
        elif self.transitions >= self.warmup_until and self.agent.can_update():
            # SAC mixes protected rows itself (on the GPU inside its recorded
            # update graph when enabled); other learners receive a mixed batch.
            source = self.protection.mixing_source() if self.protection is not None else None
            direct = source is not None and getattr(self.agent, "accepts_protected_replay", False)
            for _ in range(self.config.training.updates_per_batch):
                if direct:
                    self.last_losses = self.agent.update(protected=source[0], protected_fraction=source[1])
                    continue
                mixed = self.protection.batch(self.agent) if self.protection is not None else None
                self.last_losses = self.agent.update(mixed) if mixed is not None else self.agent.update()
            self.policy_refill = True

    def _checkpoint_payload(self, identifier, *, include_replay=None):
        return {
            "schema_version": 1, "kind": "training", "checkpoint_id": identifier,
            "algorithm": self.config.algorithm,
            "run_id": self.run_id, "config": self.config.to_dict(), "config_hash": config_hash(self.config),
            "transitions": self.transitions, "curriculum_state": self.state.to_dict(),
            "stage_simulated_seconds_before": self.stage_simulated_seconds_before,
            "last_gate_updates": self.last_gate_updates, "warmup_until": self.warmup_until,
            "last_gate_actor_updates": self.last_gate_actor_updates,
            "policy_refill": self.policy_refill, "next_eval_seed": self.next_eval_seed,
            "reward_history_refill_steps": self.reward_history_refill_steps,
            "latest_evaluation": self.latest_evaluation, "qualified_actor": self.qualified_actor,
            "stage_best_score": self.stage_best_score,
            "best_checkpoint_pair": self.best_checkpoint_pair,
            **({"adaptive_curriculum_state": self.adaptive.state_dict(),
                "adaptive_best_score": self.adaptive_best_score} if self.adaptive is not None else {}),
            **({"multiobjective_progress": self.multiobjective.to_dict(),
                "multiobjective_episode_costs": self.episode_costs.clone(),
                "feasible_actor": self.feasible_actor} if self.multiobjective is not None else {}),
            "active_dynamics": self.active_dynamics,
            "pending_gate": self.pending_gate, "latest_snapshot": self.latest_snapshot,
            "agent": self.agent.state_dict(include_replay=(self.config.training.save_replay
                if include_replay is None else include_replay)),
            "environment_state": self.env.simulation_state_dict(),
            **({"state_restart_state": self.restarts.state_dict()} if self.restarts is not None else {}),
            **({"policy_protection_state": self.protection.state_dict(include_replay=(
                self.config.training.save_replay if include_replay is None else include_replay))}
               if self.protection is not None else {}),
            "random_action_state": self.random_actions.state_dict(),
            "learning_rate_schedule": self.lr_schedule.state_dict(),
            "runtime_revision": self.runtime_revision, "last_runtime_command": self.last_runtime_command,
            "completed_episodes": int(self.completed_episodes.item()), **self._time_fields(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if self._uses_cuda() else [],
        }

    def save_checkpoint(self, filename="latest.pt", wait=False):
        self._poll_publications(wait=wait)
        if self.pending_checkpoint is not None:
            return None
        identifier = uuid.uuid4().hex
        payload = clone_tensor_state(self._checkpoint_payload(identifier))
        ready = self._record_ready_events()
        def write_checkpoint():
            for event in ready:
                event.synchronize()
            return publish_training_checkpoint(self.output, payload, filename)
        future = self.checkpoint_writer.submit(write_checkpoint)
        if wait:
            # A requested (e.g. final) checkpoint must exist: errors propagate.
            path = future.result()
            self.last_checkpoint_path, self.last_checkpoint_id = str(path), identifier
            return Path(path)
        self.pending_checkpoint = future, identifier
        return future

    def write_status(self, status, *, required=False):
        payload = {
            "schema_version": 1, "run_id": self.run_id, "status": status, "updated_utc": _utc(),
            "process_id": os.getpid(),
            "algorithm": self.config.algorithm,
            "transitions": self.transitions, "gradient_updates": self.agent.gradient_updates,
            "actor_updates": self.agent.actor_updates,
            "stage_index": self.state.stage_index,
            "stage_count": len(self.gate_config.scales()) if self.gate_config.enabled else 1,
            "friction_scale": self.scale, "passed_checks": self.state.passed_checks,
            "active_dynamics": self.active_dynamics, "best_checkpoint_pair": self.best_checkpoint_pair,
            "resume_source_snapshot_id": self.resume_source_snapshot_id,
            "required_passes": self.gate_config.consecutive_passes,
            "curriculum_complete": self.curriculum_complete, "stage_passed": self.state.stage_passed,
            "pending_gate": None if self.pending_gate is None else self.pending_gate["request"],
            "last_evaluation": self.latest_evaluation, "latest_snapshot": self.latest_snapshot,
            "last_checkpoint_path": self.last_checkpoint_path, "last_checkpoint_id": self.last_checkpoint_id,
            "metrics": self.last_metrics,
            "learning_rate_schedule": self.lr_schedule.status(),
            "runtime_revision": self.runtime_revision, "control_session_id": self.control_session_id,
            "runtime": self._runtime_status(),
            "reward": self.config.reward.to_dict(), "reward_hash": self.config.reward.digest,
            "status_write_failures": self.status_write_failures,
            "completed_episodes": int(self.completed_episodes.item()), **self._time_fields(),
        }
        if self.multiobjective is not None:
            payload["multiobjective"] = {**self.multiobjective.status(),
                "learner": self.agent.multiobjective_status()}
        if self.restarts is not None:
            payload["state_restarts"] = self.restarts.status()
        if self.protection is not None:
            payload["policy_protection"] = self.protection.status()
        if self.adaptive is not None:
            payload["adaptive"] = self.adaptive.status(self.transitions)
            payload["passed_checks"] = self.adaptive.pass_streak
            payload["required_passes"] = self.adaptive.config.evaluation.passes_to_increase
            payload["stage_passed"] = self.adaptive.target_qualified
        lease = getattr(self, "run_lease", None)
        if lease is not None:
            payload["run_manager"] = {"root": str(lease.registry.root), "entry_id": lease.token}
            lease.update(run_id=self.run_id, status=status, transitions=self.transitions)
        try:
            write_json_atomic(self.output / "status.json", payload,
                              retry_timeout=2.0 if required else .2)
        except AtomicReplaceBlocked as error:
            if required:
                raise
            self.status_write_failures += 1
            self._status_pending_failures += 1
            now = time.monotonic()
            if now - self._last_status_warning >= 30.:
                print(f"[status warning] Windows blocked status.json replacement; keeping its previous "
                      f"complete contents and continuing learning at step {self.transitions:,}. "
                      f"Deferred writes: {self._status_pending_failures}. {error}", flush=True)
                self._last_status_warning = now
            return False
        if self._status_pending_failures:
            print(f"[status recovery] Published status at step {self.transitions:,} after "
                  f"{self._status_pending_failures} deferred refreshes.", flush=True)
            self._status_pending_failures = 0
        return True

    def maybe_log(self, force=False, status="training"):
        now = time.perf_counter()
        if not force and now - self.last_log_time < self.config.training.log_every_seconds:
            return
        # Explicit scalar telemetry transfers are throttled here. Framework
        # distribution/optimizer internals may also synchronize CUDA; this is
        # not a claim that the entire learner has zero host synchronization.
        scalars = {key: float(value.detach().cpu()) for key, value in self.last_losses.items()}
        gpu = next((device for device in (self.learner_device, self.device) if device.type == "cuda"), None)
        totals = self.accumulators.detach().cpu().tolist()
        if self.collection_events:
            # Telemetry's CPU transfer above has completed this stream. Event
            # timings therefore include actual CUDA execution, not just launch
            # latency, and no synchronization was added to a physics frame.
            self.collection_seconds = sum(first.elapsed_time(last) for first, last in self.collection_events) / 1000
        now = time.perf_counter()
        elapsed = max(now - self.last_log_time, 1e-9)
        count = self.transitions - self.last_log_steps
        episodes = totals[1]
        schedule = self.lr_schedule.status()
        rates = schedule["current_rates"]
        self.last_metrics = {
            **self._time_fields(), "utc": _utc(),
            "metric_transitions": self.transitions, "algorithm": self.config.algorithm,
            "runtime_revision": self.runtime_revision, "reward_revision": self.config.reward.revision,
            "training/total_completed_episodes": int(self.completed_episodes.item()),
            "learner_steps_per_second": count / elapsed,
            "collection_steps_per_second": count / max(self.collection_seconds, 1e-9),
            "updates_per_second": (self.agent.gradient_updates - self.last_log_updates) / elapsed,
            "gradient_updates": self.agent.gradient_updates,
            "actor_updates": self.agent.actor_updates,
            "alpha_updates": self.agent.alpha_updates,
            "target_updates": self.agent.target_updates,
            "lr_actor": rates["actor"], "lr_critic": rates["critic"], "lr_alpha": rates["alpha"],
            "actor_grad_norm": scalars.get("actor_grad_norm"),
            "critic_grad_norm": scalars.get("critic_grad_norm"),
            "alpha_grad_norm": scalars.get("alpha_grad_norm"),
            "actor_updated": scalars.get("actor_updated"),
            "alpha_updated": scalars.get("alpha_updated"),
            "target_updated": scalars.get("target_updated"),
            "lr_reductions": self.lr_schedule.reductions,
            "lr_bad_evaluations": schedule["num_bad_evals"],
            "lr_cooldown_remaining": schedule["cooldown_remaining"],
            "lr_grace_remaining": schedule["grace_remaining"],
            "lr_best_return": schedule["best"],
            "gradient_updates_per_new_transition": (self.agent.gradient_updates - self.last_log_updates) / max(count, 1),
            "sampled_rows_per_new_transition": ((self.agent.samples_optimized_total - self.last_log_optimized_samples)
                if self.config.on_policy else (self.agent.gradient_updates - self.last_log_updates)
                * self.config.algorithm_config.batch_size) / max(count, 1),
            "nominal_replay_seconds_per_env": len(self.agent.replay)
                * self.active_simulator.control_dt / self.config.training.num_envs,
            "friction_scale": self.scale, "replay_size": len(self.agent.replay),
            "stage_index": self.state.stage_index, "stage_name": self.active_dynamics["name"],
            "phase": self.active_dynamics["phase"],
            "delay_samples_min": self.active_dynamics["delay_range"][0],
            "delay_samples_max": self.active_dynamics["delay_range"][1],
            "friction_scale_min": self.active_dynamics["friction_range"][0],
            "friction_scale_max": self.active_dynamics["friction_range"][1],
            "penalty_fraction": self.active_dynamics["penalty_fraction"],
            "operating_clearance": self.active_environment_settings.operating_clearance,
            "training/step_reward": totals[0] / max(count, 1),
            "training/completed_episodes": int(episodes),
            "training/episode_return": totals[2] / episodes if episodes else None,
            "training/final_success_rate": totals[3] / episodes if episodes else None,
            "training/rail_hit_rate": totals[4] / episodes if episodes else None,
            "training/clearance_violation_rate": totals[7] / episodes if episodes else None,
            "training/boundary_violation_rate": totals[8] / episodes if episodes else None,
            "training/rms_normalized_action": math.sqrt(max(totals[5], 0) / max(count, 1)),
            "training/rms_command_voltage": (math.sqrt(max(totals[9], 0) / max(count, 1)) if self.config.learning_schedule.enabled else
                                             math.sqrt(max(totals[5], 0) / max(count, 1)) * self.active_simulator.input_voltage_limit),
            "training/rms_applied_voltage": (math.sqrt(max(totals[10], 0) / max(count, 1)) if self.config.learning_schedule.enabled else
                                             math.sqrt(max(totals[6], 0) / max(count, 1)) / self.active_simulator.force_per_volt),
            "training/rms_applied_force": math.sqrt(max(totals[6], 0) / max(count, 1)),
            "loss_actor": scalars.get("loss_actor"), "loss_qvalue": scalars.get("loss_qvalue"),
            "actor_q_loss": scalars.get("actor_q_loss"),
            "actor_policy_loss": scalars.get("actor_policy_loss"),
            "loss_value": scalars.get("loss_value"),
            "ppo_approx_kl": scalars.get("ppo_approx_kl"), "ppo_clip_fraction": scalars.get("ppo_clip_fraction"),
            "explained_variance": scalars.get("explained_variance"),
            "ppo_epochs_completed": scalars.get("ppo_epochs_completed"),
            "ppo_minibatches": scalars.get("ppo_minibatches"),
            "ppo_rollout_samples": scalars.get("ppo_rollout_samples"),
            "ppo_early_stop": scalars.get("ppo_early_stop"),
            "actor_entropy_loss": scalars.get("actor_entropy_loss"),
            "actor_alpha": scalars.get("actor_alpha"),
            "loss_alpha": scalars.get("loss_alpha"), "alpha": scalars.get("alpha"),
            "entropy": scalars.get("entropy"), "q_mean": scalars.get("q_mean"), "q_std": scalars.get("q_std"),
            "gpu_allocated_bytes": torch.cuda.memory_allocated(gpu) if gpu is not None else 0,
            "gpu_reserved_bytes": torch.cuda.memory_reserved(gpu) if gpu is not None else 0,
        }
        if self.config.vector_reward:
            # D3PO: each objective's mean reward per step in the last rollout, its surrogate, diversity.
            self.last_metrics.update({key: value for key, value in scalars.items()
                                      if key.startswith("d3po_") or key == "actor_diversity_loss"})
        if self.multiobjective is not None:
            self.last_metrics.update({f"multiobjective/{key}": value for key, value in scalars.items()
                if key.startswith(("cost_q_", "lambda_", "projection_", "loss_")) or
                key in ("actor_primary_loss", "actor_constraint_loss", "dual_updates")})
            self.last_metrics["multiobjective/phase_index"] = self.multiobjective.phase_index
            self.last_metrics["multiobjective/rollback_count"] = self.multiobjective.rollback_count
            report = self.multiobjective.last_evaluation
            if report is not None:
                self.last_metrics["multiobjective/evaluation_feasible_rate"] = report["feasible_rate"]
                self.last_metrics.update({f"multiobjective/evaluation_cost_{name}": value
                    for name, value in report["objective_means"].items()})
        if self.restarts is not None:
            self.last_metrics.update(self.restarts.interval_metrics())
        if self.protection is not None:
            self.last_metrics.update(self.protection.metrics())
            if "actor_anchor_loss" in scalars:
                self.last_metrics["protection/actor_anchor_loss"] = scalars["actor_anchor_loss"]
        if self.adaptive is not None:
            if hasattr(self.adaptive, "phase_index"):
                self.last_metrics["adaptive/phase_index"] = self.adaptive.phase_index
            self.last_metrics.update({"adaptive/range_version": self.adaptive.range_version,
                "adaptive/lower": self.adaptive.lower, "adaptive/upper": self.adaptive.upper,
                "adaptive/pass_streak": self.adaptive.pass_streak, "adaptive/fail_streak": self.adaptive.fail_streak,
                "adaptive/cooldown_evaluations": self.adaptive.cooldown_remaining_evaluations})
        if any(value is not None and isinstance(value, float) and not math.isfinite(value)
               for value in self.last_metrics.values()):
            raise RuntimeError("Non-finite training metrics; stop before publishing a misleading policy")
        self.log.write(self.last_metrics, self.transitions, self.last_actions)
        self.write_status(status)
        checks = (f"adr_passes={self.adaptive.pass_streak}/{self.adaptive.config.evaluation.passes_to_increase} "
                  f"adr_failures={self.adaptive.fail_streak}/{self.adaptive.config.evaluation.failures_to_decrease} "
                  f"range_v={self.adaptive.range_version} " if self.adaptive is not None else
                  f"checks={self.state.passed_checks}/{self.gate_config.consecutive_passes} ")
        print(f"[{_utc()}] algorithm={self.config.algorithm.upper()} steps={self.transitions:,} updates={self.agent.gradient_updates:,} "
              f"sim_s/env={self.last_metrics['simulated_seconds_per_env']:.3f} "
              f"reward_rev={self.config.reward.revision} "
              f"stage={self.state.stage_index + 1} phase={self.active_dynamics['phase']} "
              f"{('objective=' + self.multiobjective.phase + ' ') if self.multiobjective is not None else ''}"
              f"friction={self.friction_description} steps/s={count / elapsed:.0f} "
              f"{checks}"
              f"lr_actor={self.last_metrics['lr_actor']:.3g} lr_critic={self.last_metrics['lr_critic']:.3g}", flush=True)
        self.accumulators.zero_()
        self.collection_seconds = 0.0
        self.collection_events.clear()
        self.last_log_time = now
        self.last_log_steps = self.transitions
        self.last_log_updates = self.agent.gradient_updates
        self.last_log_optimized_samples = getattr(self.agent, "samples_optimized_total", 0)

    def learn(self):
        while (self.transitions < self.initial_transitions + self.config.training.total_transitions
               and not (self.curriculum_complete and self.stop_on_qualification)):
            budget_end = self.initial_transitions + self.config.training.total_transitions
            if self._poll_stop():
                break
            self._poll_runtime_commands()
            self._poll_publications()
            self._poll_gate()
            if self.curriculum_complete and self.stop_on_qualification:
                break
            if self.gate_config.enabled and self.state.stage_passed and not self.state.complete:
                self._advance()
            self._collect(budget_end)
            self._poll_publications()
            self._poll_gate()
            if self.protection is not None:
                self.protection.poll()
            if self._poll_stop():
                break
            self._request_if_due()
            if self.protection is not None:
                self.protection.request_if_due()
            if self.transitions >= self.next_snapshot:
                # A gate snapshot also serves the live viewer. Do not queue
                # redundant large numbers of snapshots behind a slow disk.
                if not self.publications:
                    self._snapshot("viewer")
                self.next_snapshot = self.transitions + self.config.training.snapshot_every
            if self.transitions >= self.next_checkpoint:
                self.save_checkpoint()
                self.next_checkpoint = self.transitions + self.config.training.checkpoint_every
            self.maybe_log()

    def finish(self, status: str):
        # Natural completion gives the last already-requested independent
        # evaluation a bounded opportunity to preserve a winning pair. A stop
        # request remains responsive and does not wait for policy simulation.
        self._poll_publications(wait=True)
        self._poll_gate()
        if (self.pending_gate is not None and self.evaluator is not None and
                not self.stop_requested and self.config.evaluation.final_wait_seconds > 0):
            deadline = time.perf_counter() + self.config.evaluation.final_wait_seconds
            last_notice = 0.0
            self.write_status("final_evaluation")
            print("Training budget reached. Waiting for the final pending evaluation "
                  "to save any new best actor/checkpoint pair.", flush=True)
            while self.pending_gate is not None and time.perf_counter() < deadline:
                self._poll_gate()
                if self.pending_gate is None or self._poll_stop():
                    break
                if self.evaluator.poll() is not None:
                    break
                now = time.perf_counter()
                if now - last_notice >= 10.0:
                    print(f"Final evaluation pending for actor at step "
                          f"{self.pending_gate['request']['snapshot_transitions']:,}; "
                          f"up to {max(0.0, deadline - now):.0f}s remaining.", flush=True)
                    self.write_status("final_evaluation")
                    last_notice = now
                time.sleep(min(0.2, max(0.0, deadline - time.perf_counter())))
            self._poll_gate()
        if self.protection is not None:
            self._finish_protection()
        if self.stop_requested:
            status = "stopped"
        if self.pending_gate is not None:
            self._event("evaluation_pending_at_finish", request=self.pending_gate["request"],
                        candidate_checkpoint=self.pending_gate["snapshot"].get("candidate_checkpoint_path"))
            print("An evaluation is still pending; its actor and matching candidate checkpoint "
                  "remain saved. Best refers to completed, accepted evaluations.", flush=True)
        if self.curriculum_complete and status != "stopped":
            status = "complete"
        for _, command in pending_runtime_commands(self.output, limit=256):
            self.last_runtime_command = acknowledge_runtime_command(
                self.output, command, status="rejected", revision=self.runtime_revision,
                transitions=self.transitions, gradient_updates=self.agent.gradient_updates,
                error="The learner finished before this edit was applied; resume and submit it again")
        self._snapshot("final")
        self._poll_publications(wait=True)
        final = self.save_checkpoint("final.pt", wait=True)
        self.maybe_log(force=True, status=status)
        self.metadata.update({
            "finished_utc": _utc(), "status": status, "final_transitions": self.transitions,
            "completed_additional_transitions": self.transitions - self.initial_transitions,
            "gradient_updates": self.agent.gradient_updates, **self._time_fields(),
            "friction_scale": self.scale, "curriculum_complete": self.curriculum_complete,
            "active_dynamics": self.active_dynamics, "best_checkpoint_pair": self.best_checkpoint_pair,
            "pending_best_evaluation": None if self.pending_gate is None else self.pending_gate["request"],
            "passed_checks": self.state.passed_checks, "completed_validation_batches": self.state.total_checks,
            "replay_saved": self.config.training.save_replay, "stop_requested": self.stop_requested,
            "final_checkpoint": str(final),
        })
        if self.adaptive is not None:
            self.metadata.update(adaptive=self.adaptive.status(self.transitions),
                passed_checks=self.adaptive.pass_streak,
                completed_validation_batches=len(self.adaptive.processed_evaluation_ids))
        write_json_atomic(self.output / "metadata.json", self.metadata)
        self.write_status(status)
        self.log.final_artifacts(self.latest_snapshot,
                                 [self.output / "metadata.json", self.output / "status.json",
                                  self.output / "config.yaml"])
        friction = self.active_dynamics["friction_range"]
        print(f"Run {status}; saved {final}. Friction {friction[0]:.0%}–{friction[1]:.0%}; "
              f"curriculum complete={self.curriculum_complete}.", flush=True)
        return final

    def close(self):
        try:
            if self.publisher is not None:
                self.publisher.close()
            if self.checkpoint_writer is not None:
                self.checkpoint_writer.shutdown(wait=True)
            if self.env is not None:
                self.env.close()
            if self.log is not None:
                self.log.close()
        finally:
            for sig, previous in self.previous_signals.items():
                signal.signal(sig, previous)
            if self.lock_token is not None:
                path = self.output / "LEARNER_LOCK.json"
                try:
                    if read_json(path).get("token") == self.lock_token:
                        path.unlink()
                except FileNotFoundError:
                    pass


def run_training(config: ResearchConfig, output: str | Path, resume: str | Path | None = None,
                 stop_file: str | Path | None = None, *, allow_parallel: bool = False,
                 run_manager_root: str | Path | None = None, launch_token: str | None = None) -> Path:
    """Own a process lease for the complete learner/checkpoint lifetime.

    All launchers using the same registry serialize admission. Concurrent
    learning requires an explicit flag; the same run directory is never shared.
    """
    from .run_manager import RunRegistry
    config.validate()
    registry = RunRegistry(run_manager_root)
    with registry.acquire_learner(output, config.algorithm, stop_file=stop_file,
                                  reservation_token=launch_token, allow_parallel=allow_parallel) as lease:
        # Old finished, unsaved runs in this runs folder give back their full
        # learner checkpoints. The resume source and this run are never touched.
        from .run_retention import prune_before_launch
        prune_before_launch(registry, output, resume)
        return _run_training_owned(config, output, resume, stop_file, lease=lease)


def _run_training_owned(config: ResearchConfig, output: str | Path, resume: str | Path | None = None,
                        stop_file: str | Path | None = None, *, lease=None) -> Path:
    """Train headlessly for an additional transition budget and save final.pt."""
    config.validate()
    run = _ResearchRun(config, Path(output).expanduser().resolve(),
                       None if resume is None else Path(resume).expanduser().resolve(),
                       None if stop_file is None else Path(stop_file).expanduser().resolve())
    run.run_lease = lease
    try:
        run.initialize()
        run.learn()
        status = "stopped" if run.stop_requested else "complete" if run.curriculum_complete else "budget_exhausted"
        return run.finish(status)
    except BaseException as error:
        if run.initialized:
            # A failed publisher future must not prevent a separate synchronous
            # rescue checkpoint. Keep the original learner exception visible.
            try:
                identifier = uuid.uuid4().hex
                payload = clone_tensor_state(run._checkpoint_payload(identifier))
                rescued = publish_training_checkpoint(run.output, payload, "failed.pt")
                run.last_checkpoint_id = identifier
                run.last_checkpoint_path = str(rescued)
                print(f"[recovery] Saved complete failure checkpoint at step {run.transitions:,}: {rescued}", flush=True)
            except Exception as rescue_error:
                print(f"[recovery warning] Could not save failed.pt: "
                      f"{type(rescue_error).__name__}: {rescue_error}", flush=True)
            try:
                run.metadata.update(status="error", error=f"{type(error).__name__}: {error}",
                                    finished_utc=_utc(), final_transitions=run.transitions)
                write_json_atomic(run.output / "metadata.json", run.metadata)
            except Exception as metadata_error:
                print(f"[recovery warning] Could not publish failure metadata: "
                      f"{type(metadata_error).__name__}: {metadata_error}", flush=True)
            try:
                run.write_status("error")
            except Exception as status_error:
                print(f"[recovery warning] Could not publish failure status: "
                      f"{type(status_error).__name__}: {status_error}", flush=True)
        raise
    finally:
        failing = sys.exc_info()[0] is not None
        try:
            run.close()
        except Exception as close_error:
            if not failing:
                raise
            print(f"[recovery warning] Cleanup also failed: {type(close_error).__name__}: {close_error}", flush=True)


__all__ = ["run_training", "gate_result_matches"]
