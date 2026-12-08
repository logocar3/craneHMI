"""SAC continuation through independently validated friction levels.

Physics changes only between completed ``learn`` segments. The same SAC object
retains its actor, critics, target networks and optimizers; the new environment
has a fresh observation/action history and a replay buffer containing only the
new dynamics. A transition budget can end a run, but cannot qualify a stage.

Checkpoint-embedded progress is authoritative on resume. The public status JSON
is for the GUI and never supplies progress to an older selected checkpoint.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import random
import time
from typing import Any
import uuid

import gymnasium
import numpy as np
import stable_baselines3
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from .curriculum import CurriculumConfig, CurriculumState, scale_friction
from .env import make_env
from .physics import SimulatorConfig


CHECKPOINT_SCHEMA = 1


class CurriculumSAC(SAC):
    """Use a transferred actor while refilling replay for changed dynamics.

    Only action collection differs during a transition's refill. The ordinary
    SAC learning_starts threshold still prevents gradient updates until enough
    new-dynamics experience exists. A fresh first stage retains standard random
    exploration. Prediction and checkpoint formats remain unchanged.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.curriculum_policy_refill = False

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        threshold = 0 if self.curriculum_policy_refill else learning_starts
        return super()._sample_action(threshold, action_noise, n_envs)


def _environment_dict(config) -> dict[str, Any]:
    return {name: getattr(config, name) for name in
            ("history_length", "history_stride", "recent_action_steps", "episode_seconds")}


def validate_checkpoint_environment(payload: Any, config) -> None:
    """Reject a copied/stale configuration before policy playback/evaluation."""
    if not isinstance(payload, dict) or payload.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("Unsupported or missing curriculum checkpoint metadata")
    if payload.get("active_simulator") != config.simulator.to_dict():
        raise ValueError("Checkpoint friction/physics differs from its companion config.json; use the matching saved configuration")
    if payload.get("environment") != _environment_dict(config):
        raise ValueError("Checkpoint observation history or episode duration differs from its saved configuration")


def _make_env(config, simulator):
    constructors = [
        (lambda seed=config.seed + rank: Monitor(make_env(
            simulator, history_length=config.history_length,
            episode_seconds=config.episode_seconds, seed=seed,
            history_stride=config.history_stride, recent_action_steps=config.recent_action_steps,
        ))) for rank in range(config.num_envs)
    ]
    return DummyVecEnv(constructors)


def _switch_environment(model, config, simulator) -> Any:
    """Install new dynamics without rebuilding SAC's learned modules.

    Called only outside ``learn``: its replay store and pending observations
    cannot then straddle a physics change. The transferred stochastic actor
    refills replay before gradients resume; all learned weights stay intact.
    """
    previous = model.get_env()
    replacement = _make_env(config, simulator)
    try:
        model.set_env(replacement, force_reset=True)
    except BaseException:
        replacement.close()
        raise
    model.replay_buffer.reset()
    model.learning_starts = int(model.num_timesteps) + config.curriculum.transition_warmup
    model.curriculum_policy_refill = True
    if model.ep_info_buffer is not None:
        model.ep_info_buffer.clear()
    if model.ep_success_buffer is not None:
        model.ep_success_buffer.clear()
    if previous is not None:
        previous.close()
    return replacement


def _fingerprint(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _stage_path(output: Path, state: CurriculumState, settings: CurriculumConfig) -> Path:
    return output / "stages" / f"stage_{state.stage_index:02d}_friction_{state.scale(settings):.3f}"


def _contains_run_artifacts(output: Path) -> bool:
    """Do not relabel orphaned checkpoints/logs with a new stage configuration."""
    names = ("config.json", "curriculum_status.json", "metadata.json", "target_config.json",
             "progress.csv", "curriculum_evaluations.csv", "stages")
    return (any((output / name).exists() for name in names) or
            any(output.glob("*.zip")) or any(output.glob("replay_buffer*")))


def _save_model_atomic(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.zip")
    model.save(temporary)
    temporary.replace(path)


def _next_validation_seeds(config, state: CurriculumState) -> list[int]:
    """Fresh deterministic batches, separate from training and default testing."""
    count = config.curriculum.validation_episodes
    blocked = set(state.used_seeds)
    blocked.update(range(config.seed, config.seed + config.num_envs))
    # The independent final-test default is 20 episodes. Keep a larger block
    # reserved when the curriculum itself uses more episodes per batch.
    blocked.update(range(config.test_seed, config.test_seed + max(20, count)))
    candidate = config.eval_seed
    if state.used_seeds:
        candidate = max(candidate, max(state.used_seeds) + 1)
    result = []
    while len(result) < count:
        if candidate not in blocked:
            result.append(candidate)
        candidate += 1
    return result


class _SegmentCallback(BaseCallback):
    """Cancellation/checkpoints only. Gate evaluation runs after learn returns."""

    def __init__(self, owner):
        super().__init__(verbose=0)
        self.owner = owner

    def _on_step(self) -> bool:
        if self.owner.poll_stop():
            return False
        if self.num_timesteps >= self.owner.next_checkpoint:
            self.owner.save_stage("last_model.zip")
            self.owner.next_checkpoint = ((self.num_timesteps // self.owner.config.checkpoint_every) + 1) * self.owner.config.checkpoint_every
        # A small status write rate gives GUI progress without changing rollout
        # timing or writing on every one of the 500 Hz model samples.
        if time.perf_counter() - self.owner.last_status_wall >= 1.0:
            self.owner.write_status("training")
        return True


class _CurriculumRun:
    def __init__(self, config, output: Path):
        self.config = config
        self.output = output
        self.settings = config.curriculum
        self.target = config.curriculum_target_simulator or config.simulator
        self.state = CurriculumState()
        self.active = scale_friction(self.target, 0.0)
        self.run_id = uuid.uuid4().hex
        self.model = None
        self.env = None
        self.last_gate_updates = 0
        self.stage_best_score = None
        self.last_evaluation = None
        self.checkpoint_path = None
        self.checkpoint_id = None
        self.stop_requested = False
        self.stop_path = Path(config.stop_file).expanduser() if config.stop_file else None
        self.last_status_wall = 0.0
        self.started = time.perf_counter()
        self.initial_steps = 0
        self.next_checkpoint = config.checkpoint_every
        self.metadata = {}

    def poll_stop(self) -> bool:
        if not self.stop_requested and self.stop_path is not None and self.stop_path.exists():
            self.stop_requested = True
            print("Curriculum stop requested; retaining this friction stage and saving the current policy.", flush=True)
        return self.stop_requested

    def snapshot_payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": CHECKPOINT_SCHEMA,
            "run_id": self.run_id,
            "settings": self.settings.to_dict(),
            "target_simulator": self.target.to_dict(),
            "active_simulator": self.active.to_dict(),
            "environment": _environment_dict(self.config),
            "friction_scale": self.state.scale(self.settings),
            "state": self.state.to_dict(),
            "model_timesteps": int(self.model.num_timesteps),
            "model_updates": int(self.model._n_updates),
            "learning_starts": int(self.model.learning_starts),
            "policy_refill": bool(self.model.curriculum_policy_refill),
            "last_gate_updates": int(self.last_gate_updates),
            "validation_seed_start": self.config.eval_seed,
            "stage_best_score": self.stage_best_score,
            "last_evaluation": self.last_evaluation,
        }
        payload["checkpoint_id"] = _fingerprint(payload)
        return payload

    def active_configuration(self) -> dict[str, Any]:
        from .training import configuration_dict

        active_config = replace(self.config, simulator=self.active, curriculum_target_simulator=self.target)
        record = configuration_dict(active_config)
        record["curriculum_stage"] = {
            "stage_index": self.state.stage_index,
            "stage_count": len(self.settings.scales()),
            "friction_scale": self.state.scale(self.settings),
            "complete": self.state.complete,
            "note": "simulator describes this checkpoint's active physics; curriculum_target_simulator is the final target",
        }
        return record

    def write_stage_config(self) -> Path:
        from .training import _json_write

        directory = _stage_path(self.output, self.state, self.settings)
        directory.mkdir(parents=True, exist_ok=True)
        _json_write(directory / "config.json", self.active_configuration())
        return directory

    def save_stage(self, filename: str) -> Path:
        directory = self.write_stage_config()
        self.model.curriculum_checkpoint = self.snapshot_payload()
        path = directory / filename
        _save_model_atomic(self.model, path)
        self.checkpoint_path = str(path)
        self.checkpoint_id = self.model.curriculum_checkpoint["checkpoint_id"]
        return path

    def write_status(self, status: str) -> None:
        from .training import _json_write

        latest = self.last_evaluation or {}
        summary = {
            "schema_version": 1,
            "run_id": self.run_id,
            "status": status,
            "stage_index": self.state.stage_index,
            "stage_count": len(self.settings.scales()),
            "friction_scale": self.state.scale(self.settings),
            "passed_checks": self.state.passed_checks,
            "required_passes": self.settings.consecutive_passes,
            "total_timesteps": int(self.model.num_timesteps),
            "stage_timesteps": int(self.model.num_timesteps) - self.state.stage_started_step,
            "gradient_updates": int(self.model._n_updates),
            "final_success_rate": latest.get("final_success_rate"),
            "rail_hit_rate": latest.get("rail_hit_rate"),
            "final_success_threshold": self.settings.final_success_threshold,
            "rail_hit_threshold": self.settings.rail_hit_threshold,
            "validation_episodes": self.settings.validation_episodes,
            "next_evaluation_step": self.state.next_evaluation_step(self.settings),
            "complete": self.state.complete,
            "stage_passed": self.state.stage_passed,
            "target_simulator": self.target.to_dict(),
            "active_simulator": self.active.to_dict(),
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_id": self.checkpoint_id,
            "last_evaluation": self.last_evaluation,
            "state": self.state.to_dict(),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        _json_write(self.output / "curriculum_status.json", summary)
        self.last_status_wall = time.perf_counter()

    def initialize(self) -> None:
        from .training import _algorithm_kwargs, _checkpoint_config, _json_write, configuration_dict, load_configuration

        torch.set_num_threads(self.config.torch_threads)
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        if self.config.resume:
            resume = Path(self.config.resume).expanduser().resolve()
            original = load_configuration(_checkpoint_config(resume))
            if not original.curriculum.enabled:
                raise ValueError("Resume a curriculum checkpoint, or start a new friction curriculum without --resume")
            if original.net_arch != self.config.net_arch or original.ent_coef != self.config.ent_coef:
                raise ValueError("Curriculum resume requires the original network architecture and entropy coefficient setting")
            if _environment_dict(original) != _environment_dict(self.config) or original.simulator != self.config.simulator:
                raise ValueError("Curriculum resume requires the selected checkpoint's original active physics and observation configuration")
            self.active = original.simulator
            self.env = _make_env(self.config, self.active)
            self.model = CurriculumSAC.load(
                str(resume), env=self.env, device=self.config.device,
                learning_rate=self.config.learning_rate, buffer_size=self.config.buffer_size,
                batch_size=self.config.batch_size, gamma=self.config.gamma, tau=self.config.tau,
                train_freq=(self.config.train_freq, "step"),
                gradient_steps=self.config.effective_gradient_steps, seed=self.config.seed,
            )
            payload = getattr(self.model, "curriculum_checkpoint", None)
            validate_checkpoint_environment(payload, original)
            if payload.get("settings") != self.settings.to_dict():
                raise ValueError("Resume uses the selected checkpoint's original curriculum thresholds and schedule")
            target = SimulatorConfig.from_dict(payload["target_simulator"])
            expected_target = self.config.curriculum_target_simulator or original.curriculum_target_simulator
            if expected_target is None or target != expected_target:
                raise ValueError("Curriculum target differs from the checkpoint; use its original target configuration")
            self.target = target
            self.state = CurriculumState.from_dict(payload["state"], self.settings)
            if scale_friction(self.target, self.state.scale(self.settings)) != self.active:
                raise ValueError("Checkpoint active friction does not match its target and saved stage")
            if payload.get("model_timesteps") != self.model.num_timesteps or payload.get("model_updates") != self.model._n_updates:
                raise ValueError("Curriculum progress does not belong to the selected model counters")
            if (payload.get("learning_starts") != self.model.learning_starts or
                    payload.get("policy_refill") != self.model.curriculum_policy_refill):
                raise ValueError("Curriculum replay warm-up metadata differs from the selected model")
            self.last_gate_updates = int(payload["last_gate_updates"])
            if not 0 <= self.last_gate_updates <= self.model._n_updates:
                raise ValueError("Invalid saved curriculum gradient-update count")
            if (self.state.stage_started_step > self.model.num_timesteps or
                    (self.state.last_eval_step is not None and self.state.last_eval_step > self.model.num_timesteps)):
                raise ValueError("Saved curriculum progress is ahead of its selected checkpoint")
            if payload.get("validation_seed_start") != self.config.eval_seed:
                raise ValueError("Resume requires the original validation seed start")
            if set(range(self.config.seed, self.config.seed + self.config.num_envs)).intersection(self.state.used_seeds):
                raise ValueError("New training seeds overlap already used curriculum validation seeds")
            expected_id = _fingerprint({key: value for key, value in payload.items() if key != "checkpoint_id"})
            if payload.get("checkpoint_id") != expected_id:
                raise ValueError("Curriculum checkpoint metadata is inconsistent")
            self.run_id = payload["run_id"]
            self.stage_best_score = payload.get("stage_best_score")
            self.last_evaluation = payload.get("last_evaluation")
            self.checkpoint_path = str(resume)
            self.checkpoint_id = expected_id
            if self.config.replay_buffer:
                replay_path = Path(self.config.replay_buffer).expanduser().resolve()
                sidecar = replay_path.with_name(replay_path.name + ".curriculum.json")
                if not sidecar.is_file():
                    raise ValueError("Curriculum replay needs its matching .curriculum.json sidecar")
                replay_info = json.loads(sidecar.read_text(encoding="utf-8"))
                if replay_info.get("checkpoint_id") != expected_id or replay_info.get("n_envs") != self.config.num_envs:
                    raise ValueError("Replay belongs to another checkpoint, friction stage, or environment count")
                self.model.load_replay_buffer(str(replay_path))
                if self.model.replay_buffer.n_envs != self.config.num_envs:
                    raise ValueError("Replay buffer num_envs differs from this run")
            else:
                warmup = self.config.learning_starts if self.state.stage_index == 0 else self.settings.transition_warmup
                self.model.learning_starts = int(self.model.num_timesteps) + warmup
                self.model.curriculum_policy_refill = self.model._n_updates > 0
        else:
            self.env = _make_env(self.config, self.active)
            self.model = CurriculumSAC("MlpPolicy", self.env, **_algorithm_kwargs(self.config))

        # Never append an earlier selected checkpoint into a newer run's history.
        if _contains_run_artifacts(self.output):
            status_path = self.output / "curriculum_status.json"
            if not self.config.resume or not status_path.is_file():
                raise FileExistsError("This output already contains a run; choose a new output directory")
            previous = json.loads(status_path.read_text(encoding="utf-8"))
            if (previous.get("run_id") != self.run_id or
                    previous.get("total_timesteps") != self.model.num_timesteps or
                    previous.get("stage_index") != self.state.stage_index or
                    previous.get("checkpoint_id") != self.checkpoint_id):
                raise ValueError("This output contains a different or newer curriculum state; resume the selected checkpoint into a new directory")

        self.output.mkdir(parents=True, exist_ok=True)
        self.initial_steps = int(self.model.num_timesteps)
        self.next_checkpoint = ((self.initial_steps // self.config.checkpoint_every) + 1) * self.config.checkpoint_every
        self.model.set_logger(configure(str(self.output), ["stdout", "csv"] if self.config.verbose else ["csv"]))
        # Keep root final checkpoint/config paired while resuming; training-stage
        # snapshots always have a separate, physically correct config beside them.
        if not (self.output / "final_model.zip").exists():
            _json_write(self.output / "config.json", self.active_configuration())
        target_config = replace(self.config, simulator=self.target, curriculum_target_simulator=self.target)
        _json_write(self.output / "target_config.json", configuration_dict(target_config))
        self.write_stage_config()
        self.metadata = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "torch": torch.__version__, "gymnasium": gymnasium.__version__,
                         "stable_baselines3": stable_baselines3.__version__},
            "run_id": self.run_id, "algorithm": "SAC with success-gated friction curriculum",
            "device": str(self.model.device), "torch_threads": torch.get_num_threads(),
            "initial_timesteps": self.initial_steps,
            "requested_additional_timesteps": self.config.total_timesteps,
            "training_seeds": list(range(self.config.seed, self.config.seed + self.config.num_envs)),
            "validation_seed_start": self.config.eval_seed,
            "suggested_test_seed_start": self.config.test_seed,
            "replay_buffer_restored": bool(self.config.replay_buffer),
            "curriculum": self.settings.to_dict(),
            "target_simulator": self.target.to_dict(),
            "observation_dim": int(np.prod(self.model.observation_space.shape)),
            "actor_and_critic_same_history": True,
            "stage_transfer": "same actor, critics, target networks and optimizers; fresh environment and replay",
            "reproducibility": "seeded CPU run; resume does not restore a live environment or every RNG state",
        }
        _json_write(self.output / "metadata.json", self.metadata)
        self.write_status("complete" if self.state.complete else "training")
        print(f"Friction curriculum: stage {self.state.stage_index + 1}/{len(self.settings.scales())}, "
              f"{self.state.scale(self.settings):.0%} of target friction. "
              f"Need {self.settings.consecutive_passes} consecutive checks with final success "
              f">= {self.settings.final_success_threshold:.0%} and rail hits <= {self.settings.rail_hit_threshold:.0%}.", flush=True)

    def evaluate_gate(self) -> bool:
        from .training import _EvaluationCancelled, _json_write, evaluate_model
        import csv

        if self.model._n_updates <= self.last_gate_updates:
            return False
        seeds = _next_validation_seeds(self.config, self.state)
        evaluation_id = f"{self.run_id}:check:{self.state.total_checks + 1}"
        self.write_status("validating")
        print(f"Curriculum check {self.state.total_checks + 1}: friction {self.state.scale(self.settings):.0%}, "
              f"{len(seeds)} fresh episodes, seeds {seeds[0]}..{seeds[-1]}.", flush=True)
        try:
            result = evaluate_model(
                self.model, self.active, self.config.history_length,
                self.config.episode_seconds, seeds, deterministic=True,
                history_stride=self.config.history_stride,
                recent_action_steps=self.config.recent_action_steps,
                stop_requested=self.poll_stop,
            )
        except _EvaluationCancelled:
            print("Curriculum validation cancelled; no partial result or passing check was recorded.", flush=True)
            return False
        decision = self.state.observe(result.summary, int(self.model.num_timesteps), evaluation_id, self.settings)
        if not decision.counted:
            # The runner controls full batches and cadence. Treat unexpected
            # invalid metrics as an error, never silently retry until passing.
            raise ValueError(f"Curriculum validation was not countable: {decision.reason}")
        self.last_gate_updates = int(self.model._n_updates)
        self.last_evaluation = {"timesteps": int(self.model.num_timesteps),
                                "evaluation_id": evaluation_id, **result.summary}
        score = (result.summary["final_success_rate"], -result.summary["rail_hit_rate"], result.summary["mean_return"])
        directory = self.write_stage_config()
        if self.stage_best_score is None or score > tuple(self.stage_best_score):
            self.stage_best_score = list(score)
            self.save_stage("best_model.zip")
            _json_write(directory / "best_evaluation.json", self.last_evaluation)
        row = {
            "timesteps": int(self.model.num_timesteps), "stage_index": self.state.stage_index,
            "friction_scale": self.state.scale(self.settings), "evaluation_id": evaluation_id,
            "first_seed": seeds[0], "last_seed": seeds[-1], "episodes": len(seeds),
            "final_success_rate": result.summary["final_success_rate"],
            "success_rate": result.summary["success_rate"],
            "rail_hit_rate": result.summary["rail_hit_rate"],
            "mean_return": result.summary["mean_return"], "passed": decision.passed,
            "passed_checks": self.state.passed_checks, "decision": decision.action,
            "elapsed_wall_seconds": time.perf_counter() - self.started,
        }
        log = self.output / "curriculum_evaluations.csv"
        with log.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if log.stat().st_size == 0:
                writer.writeheader()
            writer.writerow(row)
        for key in ("final_success_rate", "success_rate", "rail_hit_rate", "mean_return"):
            self.model.logger.record("curriculum/" + key, result.summary[key])
        self.model.logger.record("curriculum/friction_scale", self.state.scale(self.settings))
        self.model.logger.record("curriculum/passed_checks", self.state.passed_checks)
        self.model.logger.dump(int(self.model.num_timesteps))
        outcome = "PASS" if decision.passed else "HOLD"
        print(f"Curriculum {outcome}: friction {self.state.scale(self.settings):.0%}, "
              f"final success {result.summary['final_success_rate']:.0%}, rail hits {result.summary['rail_hit_rate']:.0%}, "
              f"consecutive checks {self.state.passed_checks}/{self.settings.consecutive_passes}.", flush=True)
        if self.state.stage_passed:
            self.save_stage("passed_model.zip")
            _json_write(directory / "passed_evaluation.json", self.last_evaluation)
        self.save_stage("last_model.zip")
        self.write_status("complete" if self.state.complete else "stage_passed" if self.state.stage_passed else "training")
        return True

    def advance(self) -> None:
        previous = self.state.scale(self.settings)
        previous_state, previous_active = self.state, self.active
        next_state = CurriculumState.from_dict(self.state.to_dict(), self.settings)
        next_state.advance(int(self.model.num_timesteps), self.settings)
        next_active = scale_friction(self.target, next_state.scale(self.settings))
        try:
            self.env = _switch_environment(self.model, self.config, next_active)
            self.state, self.active = next_state, next_active
        except KeyboardInterrupt:
            # A keyboard interrupt can arrive between set_env() and replay.reset().
            # Restore the qualified previous stage with a fresh matching replay;
            # finish() must never save new-stage metadata beside old-stage data.
            self.env = _switch_environment(self.model, self.config, previous_active)
            self.state, self.active = previous_state, previous_active
            raise
        self.stage_best_score = None
        self.last_evaluation = None
        self.save_stage("last_model.zip")
        self.write_status("training")
        print(f"Increasing friction {previous:.0%} -> {self.state.scale(self.settings):.0%}. "
              f"Transferred SAC weights/optimizers; cleared replay and reset histories. "
              f"Refilling replay with {self.settings.transition_warmup:,} stochastic-policy transitions before new gradient updates, "
              "then waiting for the next passed checks.", flush=True)

    def finish(self, status: str, interrupted: bool) -> Path:
        from .training import _json_write

        self.save_stage("last_model.zip")
        # Both aliases contain the same embedded state and are paired with the
        # active-stage configuration, even when the target has not been reached.
        payload = self.snapshot_payload()
        self.model.curriculum_checkpoint = payload
        final_path = self.output / "final_model.zip"
        _save_model_atomic(self.model, final_path)
        _save_model_atomic(self.model, self.output / "last_model.zip")
        _json_write(self.output / "config.json", self.active_configuration())
        self.checkpoint_path = str(final_path)
        self.checkpoint_id = payload["checkpoint_id"]
        if self.state.complete:
            _save_model_atomic(self.model, self.output / "curriculum_complete_model.zip")
        if self.config.save_replay:
            replay = self.output / "replay_buffer.pkl"
            self.model.save_replay_buffer(str(replay))
            _json_write(replay.with_name(replay.name + ".curriculum.json"), {
                "schema_version": 1, "checkpoint_id": self.checkpoint_id,
                "run_id": self.run_id, "n_envs": self.config.num_envs,
                "model_timesteps": int(self.model.num_timesteps),
                "friction_scale": self.state.scale(self.settings),
            })
        self.metadata.update({
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "final_timesteps": int(self.model.num_timesteps),
            "completed_additional_timesteps": int(self.model.num_timesteps) - self.initial_steps,
            "gradient_updates": int(self.model._n_updates),
            "wall_seconds": time.perf_counter() - self.started,
            "interrupted": interrupted, "stopped_by_request": self.stop_requested,
            "replay_buffer_saved": self.config.save_replay,
            "curriculum_status": status, "curriculum_complete": self.state.complete,
            "friction_scale": self.state.scale(self.settings),
            "stage_index": self.state.stage_index, "stage_count": len(self.settings.scales()),
            "passed_checks": self.state.passed_checks, "completed_validation_batches": self.state.total_checks,
        })
        _json_write(self.output / "metadata.json", self.metadata)
        self.write_status(status)
        if self.state.complete:
            print("Curriculum complete: the policy passed the required independent checks at 100% target friction.", flush=True)
        else:
            print(f"Curriculum incomplete ({status}): saved at {self.state.scale(self.settings):.0%} friction, "
                  f"stage {self.state.stage_index + 1}/{len(self.settings.scales())}. "
                  "Resume this checkpoint to keep training; friction was not advanced because of time or budget.", flush=True)
        return final_path


def train_curriculum(config) -> Path:
    """Train until success at full friction, a requested stop, or budget exhaustion."""
    config.validate()
    if not config.curriculum.enabled:
        raise ValueError("train_curriculum requires curriculum.enabled=true")
    output = Path(config.output).expanduser().resolve()
    if not config.resume and _contains_run_artifacts(output):
        raise FileExistsError(f"{output} already contains a run; choose another output or resume its checkpoint")
    run = _CurriculumRun(config, output)
    interrupted = False
    try:
        run.initialize()
        budget_end = run.initial_steps + config.total_timesteps
        callback = _SegmentCallback(run)
        rollout = config.num_envs * config.train_freq
        try:
            while not run.state.complete and int(run.model.num_timesteps) < budget_end:
                if run.poll_stop():
                    break
                if run.state.stage_passed:
                    run.advance()
                # Evaluation follows completed gradient updates. The segment
                # always collects at least one rollout, even if a due gate was
                # postponed while initial replay was still warming up.
                next_gate = run.state.next_evaluation_step(run.settings)
                if run.model._n_updates <= run.last_gate_updates:
                    next_gate = max(next_gate, int(run.model.learning_starts) + rollout)
                count = min(budget_end - int(run.model.num_timesteps),
                            max(rollout, next_gate - int(run.model.num_timesteps)))
                run.model.learn(total_timesteps=int(count), callback=callback,
                                reset_num_timesteps=False, log_interval=20, progress_bar=False)
                if run.poll_stop():
                    break
                if run.state.due(int(run.model.num_timesteps), run.settings):
                    run.evaluate_gate()
        except KeyboardInterrupt:
            interrupted = True
            print("Curriculum interrupted; saving the current stage without advancing it.", flush=True)
        status = ("complete" if run.state.complete else "stopped" if run.stop_requested or interrupted else "budget_exhausted")
        return run.finish(status, interrupted)
    finally:
        if run.env is not None:
            run.env.close()
        if run.model is not None and getattr(run.model, "_logger", None) is not None:
            run.model.logger.close()
