"""Shared replay, runtime editing and checkpoint helpers for TD3 and TQC.

The algorithms keep their own objectives and target rules. This module shares
only experiment plumbing with the existing SAC workflow.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from typing import Any, Mapping

import torch
from torch import nn
from tensordict import TensorDictBase
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer

from .algorithm_configs import runtime_fields
from .sac import _pack_replay, _unpack_replay


def normalized_settings(config, config_type):
    if is_dataclass(config):
        values = asdict(config)
    elif isinstance(config, Mapping):
        values = dict(config)
    else:
        raise TypeError("Algorithm configuration must be a dataclass or mapping")
    result = config_type(**values)
    result.validate()
    return asdict(result)


@contextmanager
def frozen_parameters(module):
    """Keep action gradients through a critic without updating critic weights."""
    parameters = list(module.parameters())
    flags = [parameter.requires_grad for parameter in parameters]
    try:
        for parameter in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, flag in zip(parameters, flags):
            parameter.requires_grad_(flag)


@torch.no_grad()
def polyak_update(source, target, tau):
    for parameter, target_parameter in zip(source.parameters(), target.parameters(), strict=True):
        target_parameter.lerp_(parameter, float(tau))


class ReplayAgentBase:
    """Uniform replay and live-setting behavior; no shared algorithmic loss."""

    algorithm = ""
    config_type = None
    on_policy = False

    def _initialize_common(self, config, device, seed):
        self.settings = normalized_settings(config, self.config_type)
        self.device = torch.device(device)
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        storage = self.settings.get("replay_device", "same")
        self.replay_device = self.device if storage == "same" else torch.device(storage)
        self.gradient_updates = self.actor_updates = self.alpha_updates = self.target_updates = 0
        self._update_schedule = None
        self._reward_function = self._reward_simulator = self._reward_history_length = None
        # Optional extra actor loss (policy-protection anchoring); None leaves updates unchanged.
        self.actor_regularizer = None
        self.replay = self._new_replay()
        # Optional CUDA-graph replay of the update (see cuda_graph_update); set by
        # algorithms that split their update into _due/_optimize/_commit.
        self._graph = None

    def _enable_cuda_graphs(self, enabled):
        if enabled and self.device.type == "cuda":
            from .cuda_graph_update import CudaGraphUpdater
            self._graph = CudaGraphUpdater(self)

    def _invalidate_graphs(self):
        if self._graph is not None:
            self._graph.invalidate()

    @property
    def cuda_graph_status(self):
        return None if self._graph is None else self._graph.status()

    def _actor_regularization(self):
        """Extra actor loss term, or None. Called only when the actor is updated."""
        return None if self.actor_regularizer is None else self.actor_regularizer()

    def _new_replay(self):
        return TensorDictReplayBuffer(
            storage=LazyTensorStorage(int(self.settings["replay_capacity"]), device=self.replay_device),
            batch_size=int(self.settings["batch_size"]), pin_memory=False,
        )

    def reset_replay(self):
        self.replay = self._new_replay()
        self._invalidate_graphs()

    @property
    def replay_buffer(self):
        return self.replay

    def extend(self, transitions: TensorDictBase):
        self.replay.extend(transitions.detach().reshape(-1).to(self.replay_device))

    def can_update(self):
        return len(self.replay) >= int(self.settings["batch_size"])

    def _batch(self, batch, relabel=True):
        if batch is None:
            if not self.can_update():
                raise RuntimeError(f"Not enough replay transitions for one {self.algorithm.upper()} update")
            batch = self.replay.sample(batch_size=int(self.settings["batch_size"]))
        batch = batch.to(self.device).reshape(-1)
        if relabel:
            batch = self._relabel(batch)
        return batch

    def _relabel(self, batch):
        if self._reward_function is not None:
            from .rewards import relabel_batch_rewards
            batch = relabel_batch_rewards(batch, self._reward_function, self._reward_simulator,
                                          self._reward_history_length)
        return batch

    def set_reward_config(self, reward, simulator, history_length=16, *, history_steps=16):
        from .rewards import RewardFunction
        function = reward if isinstance(reward, RewardFunction) else RewardFunction(reward)
        if isinstance(history_length, bool) or not isinstance(history_length, int) or history_length < 1:
            raise ValueError("history_length must be a positive integer")
        if isinstance(history_steps, bool) or not isinstance(history_steps, int) or history_steps < 0:
            raise ValueError("history_steps must be a nonnegative integer")
        if function.required_history_steps > history_steps:
            raise ValueError(f"Reward needs {function.required_history_steps} past control samples; "
                             f"environment.reward_history_steps is {history_steps}")
        self._reward_function = function
        self._reward_simulator = simulator
        self._reward_history_length = history_length
        self._invalidate_graphs()

    def learning_rates(self):
        return {
            "actor": self.actor_optimizer.param_groups[0]["lr"],
            "critic": self.critic_optimizer.param_groups[0]["lr"],
            "alpha": None if self.alpha_optimizer is None else self.alpha_optimizer.param_groups[0]["lr"],
        }

    def runtime_settings(self):
        fields = runtime_fields(self.algorithm)
        result = {name: self.settings[name] for name in sorted(fields)}
        for name, rate in self.learning_rates().items():
            if name + "_learning_rate" in fields:
                result[name + "_learning_rate"] = rate
        return result

    def validate_runtime_settings(self, changes):
        if not isinstance(changes, Mapping):
            raise ValueError("Online optimization settings must be a mapping")
        unknown = set(changes) - runtime_fields(self.algorithm)
        if unknown:
            raise ValueError(f"These {self.algorithm.upper()} settings cannot be changed online: {sorted(unknown)}")
        if self.alpha_optimizer is None and changes.get("alpha_learning_rate") is not None:
            raise ValueError("This run has no entropy optimizer")
        for name in ("actor_learning_rate", "critic_learning_rate", "alpha_learning_rate"):
            if name in changes and changes[name] is None and not (
                    name == "alpha_learning_rate" and self.alpha_optimizer is None):
                raise ValueError(f"{name} must be a positive number for an online update")
        maximum = torch.finfo(torch.float32).max
        for name, value in changes.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) > maximum:
                raise ValueError(f"{name} is outside the representable float32 range")
        return normalized_settings({**self.settings, **dict(changes)}, self.config_type)

    def apply_runtime_settings(self, changes):
        candidate = self.validate_runtime_settings(changes)
        intervals = ("policy_update_interval", "target_update_interval")
        if any(candidate.get(name) != self.settings.get(name) for name in intervals):
            self._update_schedule = {
                "start_update": self.gradient_updates, "actor_updates": self.actor_updates,
                "alpha_updates": self.alpha_updates, "target_updates": self.target_updates,
            }
        for name, optimizer in (("actor", self.actor_optimizer), ("critic", self.critic_optimizer),
                                ("alpha", self.alpha_optimizer)):
            field = name + "_learning_rate"
            if field in changes and optimizer is not None:
                for group in optimizer.param_groups:
                    group["lr"] = float(candidate[field])
        self.settings = candidate
        # Recorded graphs hold gamma, tau, noise, clip norm and batch shape as constants.
        self._invalidate_graphs()
        return self.runtime_settings()

    def _gradient_norm(self, parameters):
        maximum = self.settings.get("max_grad_norm")
        if maximum is not None:
            return nn.utils.clip_grad_norm_(parameters, float(maximum)).detach()
        norms = [p.grad.detach().norm(2) for p in parameters if p.grad is not None]
        return torch.stack(norms).norm(2) if norms else torch.zeros((), device=self.device)

    def _counter_metrics(self, actor_due, target_due, alpha_due=False):
        values = self._counter_values(actor_due, target_due, alpha_due)
        return {key: torch.full((), float(value), device=self.device) for key, value in values.items()}

    def _counter_values(self, actor_due, target_due, alpha_due=False):
        """Host-side counters and rates reported with every update."""
        rates = self.learning_rates()
        values = {
            "actor_updates": self.actor_updates, "target_updates": self.target_updates,
            "actor_updated": actor_due, "target_updated": target_due,
            "lr_actor": rates["actor"], "lr_critic": rates["critic"],
        }
        if self.algorithm == "tqc":
            values.update(alpha_updates=self.alpha_updates, alpha_updated=alpha_due,
                          lr_alpha=rates["alpha"] or 0.0)
        return values

    def _common_state(self, include_replay):
        result = {
            "schema_version": 1, "algorithm": f"PyTorch {self.algorithm.upper()}",
            "actor_spec": self.spec, "settings": self.settings,
            "actor_optimizer": self._optimizer_state(self.actor_optimizer),
            "critic_optimizer": self._optimizer_state(self.critic_optimizer),
            "alpha_optimizer": None if self.alpha_optimizer is None else self._optimizer_state(self.alpha_optimizer),
            "gradient_updates": self.gradient_updates, "actor_updates": self.actor_updates,
            "alpha_updates": self.alpha_updates, "target_updates": self.target_updates,
            "update_schedule": None if self._update_schedule is None else dict(self._update_schedule),
        }
        if include_replay and len(self.replay):
            result["replay"] = _pack_replay(self.replay.state_dict())
        return result

    def _optimizer_state(self, optimizer):
        # CUDA-graph mode keeps Adam capturable; checkpoints use the ordinary layout.
        state = optimizer.state_dict()
        if self._graph is not None:
            from .cuda_graph_update import portable_optimizer_state
            state = portable_optimizer_state(state)
        return state

    def _validate_state(self, state):
        if state.get("schema_version") != 1 or state.get("algorithm") != f"PyTorch {self.algorithm.upper()}":
            raise ValueError(f"Unsupported {self.algorithm.upper()} checkpoint")
        if state.get("actor_spec") != self.spec or normalized_settings(state["settings"], self.config_type) != self.settings:
            raise ValueError(f"{self.algorithm.upper()} checkpoint architecture/settings differ from this run")
        names = ("gradient_updates", "actor_updates", "alpha_updates", "target_updates")
        for name in names:
            value = state.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("Checkpoint update counters are missing or invalid")
        segment = state.get("update_schedule")
        if segment is not None:
            fields = {"start_update", "actor_updates", "alpha_updates", "target_updates"}
            if not isinstance(segment, Mapping) or set(segment) != fields:
                raise ValueError("Checkpoint update schedule is missing or invalid")
            if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                   for value in segment.values()):
                raise ValueError("Checkpoint update schedule counters are invalid")
            if (segment["start_update"] > state["gradient_updates"] or
                    any(segment[name] > segment["start_update"] for name in fields - {"start_update"})):
                raise ValueError("Checkpoint update schedule counters are inconsistent")
            if segment["alpha_updates"] != (segment["actor_updates"] if self.alpha_optimizer is not None else 0):
                raise ValueError("Checkpoint update schedule entropy counters are inconsistent")
            if self.algorithm == "td3" and segment["target_updates"] != segment["actor_updates"]:
                raise ValueError("TD3 checkpoint target updates must follow actor updates")
        segment = segment or dict(start_update=0, actor_updates=0, alpha_updates=0, target_updates=0)
        step = state["gradient_updates"]
        actor_interval = self.settings["policy_update_interval"]
        actors = (segment["actor_updates"] + step // actor_interval
                  - segment["start_update"] // actor_interval)
        alpha = actors if self.alpha_optimizer is not None else 0
        if self.algorithm == "td3":
            targets = actors
        else:
            interval = self.settings["target_update_interval"]
            targets = segment["target_updates"] + step // interval - segment["start_update"] // interval
        if (state["actor_updates"], state["alpha_updates"], state["target_updates"]) != (actors, alpha, targets):
            raise ValueError("Checkpoint optimizer/target counters are inconsistent")
        if (self.alpha_optimizer is None) != (state.get("alpha_optimizer") is None):
            raise ValueError("Checkpoint entropy optimizer does not match this run")

    def _restore_common(self, state, restore_replay):
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        if self.alpha_optimizer is not None:
            self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        if self._graph is not None:
            self._graph.prepare_optimizers()
        for name in ("gradient_updates", "actor_updates", "alpha_updates", "target_updates"):
            setattr(self, name, state[name])
        segment = state.get("update_schedule")
        self._update_schedule = None if segment is None else dict(segment)
        self.reset_replay()
        restored = restore_replay and "replay" in state
        if restored:
            self.replay.load_state_dict(_unpack_replay(state["replay"], self.replay_device))
        return bool(restored)
