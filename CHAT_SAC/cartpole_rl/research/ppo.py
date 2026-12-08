"""On-policy clipped PPO with ordered rollouts and portable actor snapshots.

The actor uses the same bounded TanhNormal policy interface as SAC. PPO keeps
the exact behavior log probabilities and value estimates with every sample,
performs a bounded number of epochs on that rollout, and then discards it.
It never draws training samples from the off-policy replay buffer.

References: Schulman et al., https://arxiv.org/abs/1707.06347 and the original
PPO-Clip presentation at https://spinningup.openai.com/en/latest/algorithms/ppo.html.
"""

from __future__ import annotations

from dataclasses import asdict
import math
from typing import Any, Iterator, Mapping

import torch
from torch import nn
from tensordict import TensorDict, TensorDictBase

from .sac import _mapping, _mlp, _pack_replay, _unpack_replay, actor_spec, actor_from_spec
from .network_architectures import resolved_hidden_sizes


def _settings(config: Any, config_class=None) -> dict[str, Any]:
    if config_class is None:
        from .algorithm_configs import PPOConfig as config_class
    value = config_class(**_mapping(config))
    value.validate()
    return asdict(value)


def generalized_advantage_estimate(reward: torch.Tensor, value: torch.Tensor,
                                   next_value: torch.Tensor, terminated: torch.Tensor,
                                   done: torch.Tensor, *, gamma: float,
                                   gae_lambda: float) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE along dimension zero, keeping each vector environment independent.

    Time-limit truncations bootstrap from the recorded terminal observation,
    but stop the eligibility trace before the reset episode. True termination
    both stops the trace and removes the value bootstrap. At a rollout cutoff
    the final delta still includes its next-state value estimate.
    """
    if reward.ndim < 1 or not reward.shape[0]:
        raise ValueError("GAE requires a nonempty time dimension")
    if any(item.shape != reward.shape for item in (value, next_value, terminated, done)):
        raise ValueError("GAE reward, values and ending flags must have identical shapes")
    advantage = torch.empty_like(value)
    following = torch.zeros_like(value[0])
    bootstrap = (~terminated.bool()).to(value.dtype)
    continuation = (~done.bool()).to(value.dtype)
    deltas = reward + float(gamma) * bootstrap * next_value - value
    for time in range(reward.shape[0] - 1, -1, -1):
        following = deltas[time] + float(gamma) * float(gae_lambda) * continuation[time] * following
        advantage[time] = following
    return advantage, advantage + value


def clipped_policy_loss(log_probability: torch.Tensor, old_log_probability: torch.Tensor,
                        advantage: torch.Tensor, clip_epsilon: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Negative PPO clipped surrogate, sampled approximate KL, clip fraction."""
    log_ratio = log_probability - old_log_probability
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1.0 - float(clip_epsilon), 1.0 + float(clip_epsilon))
    loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
    approximate_kl = ((ratio - 1.0) - log_ratio).mean()
    clip_fraction = ((ratio - 1.0).abs() > float(clip_epsilon)).float().mean()
    return loss, approximate_kl, clip_fraction


def clipped_value_loss(value: torch.Tensor, old_value: torch.Tensor,
                       target: torch.Tensor, value_clip: float | None) -> torch.Tensor:
    """Half squared error, optionally with the pessimistic clipped value loss."""
    error = (value - target).square()
    if value_clip is not None:
        clipped = old_value + (value - old_value).clamp(-float(value_clip), float(value_clip))
        error = torch.maximum(error, (clipped - target).square())
    return 0.5 * error.mean()


class _RolloutView:
    """Read-only compatibility view for status/reward validation, never sampling."""

    def __init__(self, agent: "PPOAgent"):
        self.agent = agent
        self.storage = self

    def __len__(self):
        return self.agent.pending_samples

    def get(self, index):
        return self.agent._rollout().reshape(-1)[index]


class PPOAgent:
    """PPO-Clip actor/value learner with an explicitly on-policy data lifecycle."""

    algorithm = "ppo"
    on_policy = True
    state_tag = "PyTorch PPO"
    value_heads = 1         # width of state_value (one return per reward objective)

    @classmethod
    def _config_class(cls):
        from .algorithm_configs import ALGORITHM_CONFIG_TYPES
        return ALGORITHM_CONFIG_TYPES[cls.algorithm]

    def _settings(self, config: Any) -> dict[str, Any]:
        return _settings(config, self._config_class())

    def __init__(self, observation_dim: int, config: Any,
                 device: str | torch.device = "cpu", seed: int = 0):
        self.settings = self._settings(config)
        self.device = torch.device(device)
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        self.spec = actor_spec(observation_dim, resolved_hidden_sizes(self.settings, "actor"),
                               scale_mode=self.settings["actor_scale_mode"],
                               log_std_min=self.settings["log_std_min"],
                               log_std_max=self.settings["log_std_max"])
        self.actor = actor_from_spec(self.spec, self.device)
        self.critic = _mlp(observation_dim, 1, resolved_hidden_sizes(self.settings, "critic")).to(self.device)
        self.actor_parameters = list(self.actor.parameters())
        self.critic_parameters = list(self.critic.parameters())
        rate = self.settings["learning_rate"]
        self.actor_optimizer = torch.optim.Adam(self.actor_parameters,
            lr=self.settings["actor_learning_rate"] or rate, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(self.critic_parameters,
            lr=self.settings["critic_learning_rate"] or rate, eps=1e-5)
        self.alpha_optimizer = None
        self.gradient_updates = self.actor_updates = self.critic_updates = 0
        self.alpha_updates = self.target_updates = self.rollout_updates = 0
        self.samples_optimized_total = 0
        self._chunks: list[TensorDictBase] = []
        self._pending_steps = 0
        self._num_envs: int | None = None
        self.replay = _RolloutView(self)
        self._reward_function = self._reward_simulator = None
        self._reward_history_length = None
        self._reward_hash = None

    def _distribution(self, observation: torch.Tensor):
        data = TensorDict({"observation": observation}, batch_size=observation.shape[:-1],
                          device=observation.device)
        return self.actor.get_dist(data)

    @staticmethod
    def _log_probability(distribution, action: torch.Tensor) -> torch.Tensor:
        result = distribution.log_prob(action)
        if result.shape == action.shape[:-1]:
            return result.unsqueeze(-1)
        if result.shape == action.shape:
            return result.sum(-1, keepdim=True)
        raise ValueError("Policy distribution produced an unexpected log-probability shape")

    @torch.no_grad()
    def collect_action(self, observation: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        observation = observation.to(self.device)
        distribution = self._distribution(observation)
        action = distribution.sample()
        return action, {
            "old_log_prob": self._log_probability(distribution, action),
            "state_value": self.critic(observation),
            "behavior_policy_version": torch.full((*observation.shape[:-1], 1), self.actor_updates,
                                                    dtype=torch.int64, device=self.device),
        }

    def value(self, observation: torch.Tensor) -> torch.Tensor:
        return self.critic(observation.to(self.device))

    @property
    def pending_steps(self) -> int:
        return self._pending_steps

    @property
    def pending_samples(self) -> int:
        return self._pending_steps * (self._num_envs or 0)

    def _validate_chunk(self, transitions: TensorDictBase) -> None:
        if not isinstance(transitions, TensorDictBase) or len(transitions.batch_size) != 2:
            raise ValueError("PPO requires an ordered rollout with batch dimensions [time, environments]")
        if any(int(size) < 1 for size in transitions.batch_size):
            raise ValueError("PPO rollout chunks must contain time steps and environments")
        if self._num_envs is not None and transitions.batch_size[1] != self._num_envs:
            raise ValueError("PPO cannot combine rollouts with different environment counts")
        expected = (*transitions.batch_size, 1)
        for key in ("old_log_prob", "state_value", ("next", "reward"),
                    ("next", "terminated"), ("next", "truncated"), ("next", "done")):
            value = transitions.get(key, None)
            shape = (*transitions.batch_size, self.value_heads) if key == "state_value" else expected
            if value is None or value.shape != shape:
                raise ValueError(f"PPO rollout field {key!r} must have shape {shape}")
        self._validate_extra(transitions)
        for key, width in (("observation", self.spec["observation_dim"]),
                           (("next", "observation"), self.spec["observation_dim"]),
                           ("action", self.spec["action_dim"])):
            value = transitions.get(key, None)
            if value is None or value.shape != (*transitions.batch_size, width):
                raise ValueError(f"PPO rollout field {key!r} has the wrong shape")
        version = transitions.get("behavior_policy_version", None)
        if version is not None and (version.shape != expected or
                                   not bool((version == self.actor_updates).all())):
            raise ValueError("PPO rollout was collected by an older policy; discard it and collect fresh data")

    def _validate_extra(self, transitions: TensorDictBase) -> None:
        """Subclass hook: check algorithm-specific rollout fields."""

    def extend(self, transitions: TensorDictBase) -> None:
        self._validate_chunk(transitions)
        self._chunks.append(transitions.detach().clone().to(self.device))
        self._num_envs = int(transitions.batch_size[1])
        self._pending_steps += int(transitions.batch_size[0])

    def _rollout(self) -> TensorDictBase:
        if not self._chunks:
            raise RuntimeError("PPO has no pending rollout")
        return self._chunks[0] if len(self._chunks) == 1 else torch.cat(self._chunks, dim=0)

    def iter_pending_batches(self, batch_size: int = 4096) -> Iterator[TensorDictBase]:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("Pending rollout batch size must be positive")
        for chunk in self._chunks:
            rows = chunk.reshape(-1)
            for start in range(0, len(rows), batch_size):
                yield rows[start:start + batch_size]

    def discard_rollout(self) -> None:
        self._chunks = []
        self._pending_steps = 0
        self._num_envs = None

    def reset_replay(self) -> None:
        self.discard_rollout()

    def can_update(self) -> bool:
        return self._pending_steps >= self.settings["rollout_steps"]

    def learning_rates(self) -> dict[str, float | None]:
        return {"actor": self.actor_optimizer.param_groups[0]["lr"],
                "critic": self.critic_optimizer.param_groups[0]["lr"], "alpha": None}

    def runtime_settings(self) -> dict[str, Any]:
        from .algorithm_configs import runtime_fields
        result = {name: self.settings[name] for name in sorted(runtime_fields(self.algorithm))}
        result.update(actor_learning_rate=self.learning_rates()["actor"],
                      critic_learning_rate=self.learning_rates()["critic"])
        return result

    def validate_runtime_settings(self, changes: Mapping[str, Any]) -> dict[str, Any]:
        from .algorithm_configs import runtime_fields
        if not isinstance(changes, Mapping):
            raise ValueError("Online PPO optimization settings must be a mapping")
        unknown = set(changes) - runtime_fields(self.algorithm)
        if unknown:
            raise ValueError(f"These {self.algorithm.upper()} settings cannot be changed online: {sorted(unknown)}")
        for name in ("actor_learning_rate", "critic_learning_rate"):
            if name in changes and changes[name] is None:
                raise ValueError(f"{name} must be a positive number for an online update")
        for name, value in changes.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) > torch.finfo(torch.float32).max:
                raise ValueError(f"{name} is outside the representable float32 range")
        return self._settings({**self.settings, **dict(changes)})

    def apply_runtime_settings(self, changes: Mapping[str, Any]) -> dict[str, Any]:
        candidate = self.validate_runtime_settings(changes)
        for name, optimizer in (("actor", self.actor_optimizer), ("critic", self.critic_optimizer)):
            key = name + "_learning_rate"
            if key in changes:
                for group in optimizer.param_groups:
                    group["lr"] = float(candidate[key])
        # A live edit starts a fresh rollout; behavior likelihoods/advantages
        # are never mixed across optimization settings or reward revisions.
        if changes:
            self.discard_rollout()
        self.settings = candidate
        return self.runtime_settings()

    def set_reward_config(self, reward, simulator, history_length: int = 16, *, history_steps: int = 16) -> None:
        from .rewards import RewardFunction
        function = reward if isinstance(reward, RewardFunction) else RewardFunction(reward)
        if isinstance(history_length, bool) or not isinstance(history_length, int) or history_length < 1:
            raise ValueError("history_length must be positive")
        if isinstance(history_steps, bool) or not isinstance(history_steps, int) or history_steps < 0:
            raise ValueError("history_steps must be nonnegative")
        if function.required_history_steps > history_steps:
            raise ValueError(f"Reward needs {function.required_history_steps} past control samples; "
                             f"environment.reward_history_steps is {history_steps}")
        if self._reward_hash is not None and self._reward_hash != function.config.digest:
            self.discard_rollout()
        self._reward_function = function
        self._reward_simulator = simulator
        self._reward_history_length = history_length
        self._reward_hash = function.config.digest

    def _gradient_norm(self, parameters) -> torch.Tensor:
        maximum = self.settings["max_grad_norm"]
        if maximum is not None:
            return nn.utils.clip_grad_norm_(parameters, float(maximum), error_if_nonfinite=True).detach()
        norms = [parameter.grad.detach().norm(2) for parameter in parameters if parameter.grad is not None]
        result = torch.stack(norms).norm(2) if norms else torch.zeros((), device=self.device)
        if not bool(torch.isfinite(result)):
            raise FloatingPointError("Nonfinite PPO gradients")
        return result

    # ---- update hooks (overridden by D3PO) --------------------------------
    def _prepare_rollout(self, rollout: TensorDictBase):
        """Fresh rewards, then (flat rows, advantages, returns, behavior values)."""
        if self._reward_function is not None:
            from .rewards import relabel_batch_rewards
            rollout = relabel_batch_rewards(rollout, self._reward_function,
                                            self._reward_simulator, self._reward_history_length)
        old_value = rollout["state_value"]
        next_value = self.critic(rollout["next", "observation"])
        advantages, returns = generalized_advantage_estimate(
            rollout["next", "reward"], old_value, next_value,
            rollout["next", "terminated"], rollout["next", "done"],
            gamma=self.settings["gamma"], gae_lambda=self.settings["gae_lambda"])
        if self.settings["normalize_advantage"] and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return (rollout.reshape(-1), advantages.reshape(-1, 1), returns.reshape(-1, 1),
                old_value.reshape(-1, 1))

    def _minibatch_losses(self, batch: TensorDictBase, advantages: torch.Tensor, returns: torch.Tensor,
                          old_values: torch.Tensor) -> dict[str, torch.Tensor]:
        """Differentiable losses of one minibatch; must contain loss_actor,
        value_loss_weighted and ppo_approx_kl (the early-stop statistic)."""
        distribution = self._distribution(batch["observation"])
        log_probability = self._log_probability(distribution, batch["action"])
        policy_loss, approximate_kl, clip_fraction = clipped_policy_loss(
            log_probability, batch["old_log_prob"], advantages, self.settings["clip_epsilon"])
        # TanhNormal entropy has no analytic closed form. A fresh
        # reparameterized sample estimates the CURRENT policy entropy
        # and supplies its pathwise gradient when its weight is nonzero.
        entropy = -self._log_probability(distribution, distribution.rsample()).mean()
        entropy_loss = -float(self.settings["entropy_coefficient"]) * entropy
        actor_loss = policy_loss + entropy_loss
        values = self.critic(batch["observation"])
        value_loss = clipped_value_loss(values, old_values, returns, self.settings["value_clip"])
        weighted_value = float(self.settings["value_coefficient"]) * value_loss
        return {"loss_actor": actor_loss, "actor_policy_loss": policy_loss,
                "actor_entropy_loss": entropy_loss, "entropy": entropy,
                "loss_value": value_loss, "value_loss_weighted": weighted_value,
                "ppo_approx_kl": approximate_kl, "ppo_clip_fraction": clip_fraction}

    def _predict_values(self, flat: TensorDictBase) -> torch.Tensor:
        return self.critic(flat["observation"])

    def update(self, *, force: bool = False) -> dict[str, torch.Tensor]:
        """Optimize one fresh rollout, then discard it even after a KL stop.

        ``force=True`` permits a shorter final rollout when the training budget
        ends. It never permits an empty rollout or reuse of previously updated
        experience. Counts are actual minibatch optimizer steps, not epochs.
        """
        if not self.pending_samples or (not force and not self.can_update()):
            raise RuntimeError("PPO needs a complete fresh rollout before updating")
        rollout = self._rollout()
        self._validate_chunk(rollout)
        with torch.no_grad():
            flat, advantages, returns, old_values = self._prepare_rollout(rollout)
            finite = torch.stack([torch.isfinite(item).all()
                                  for item in (advantages, returns, old_values, flat["old_log_prob"])]).all()
            if not bool(finite):
                raise FloatingPointError("PPO rollout contains nonfinite advantages, returns or behavior probabilities")
        size = int(flat.batch_size[0])
        minibatches = epochs_completed = weighted_samples = 0
        early_stop = False
        totals: dict[str, torch.Tensor] = {}
        last_examined: dict[str, torch.Tensor] = {}
        for _ in range(self.settings["epochs"]):
            indices = torch.randperm(size, device=self.device)
            finished_epoch = True
            for start in range(0, size, self.settings["batch_size"]):
                selection = indices[start:start + self.settings["batch_size"]]
                batch = flat[selection]
                current = self._minibatch_losses(batch, advantages[selection], returns[selection],
                                                 old_values[selection])
                actor_loss, weighted_value = current["loss_actor"], current["value_loss_weighted"]
                approximate_kl = current["ppo_approx_kl"]
                if not bool(torch.stack([torch.isfinite(value) for value in current.values()]).all()):
                    raise FloatingPointError("PPO objective became nonfinite; no update was applied for this minibatch")
                last_examined = {name: value.detach() for name, value in current.items()}
                target = self.settings["target_kl"]
                if target is not None and bool(approximate_kl.detach() > 1.5 * float(target)):
                    early_stop = True
                    finished_epoch = False
                    break
                self.actor_optimizer.zero_grad(set_to_none=True)
                self.critic_optimizer.zero_grad(set_to_none=True)
                (actor_loss + weighted_value).backward()
                current["actor_grad_norm"] = self._gradient_norm(self.actor_parameters)
                current["critic_grad_norm"] = self._gradient_norm(self.critic_parameters)
                self.actor_optimizer.step()
                self.critic_optimizer.step()
                self.gradient_updates += 1
                self.actor_updates += 1
                self.critic_updates += 1
                minibatches += 1
                weight = len(selection)
                weighted_samples += weight
                self.samples_optimized_total += weight
                for name, value in current.items():
                    totals[name] = totals.get(name, torch.zeros((), device=self.device)) + value.detach() * weight
            if finished_epoch:
                epochs_completed += 1
            if early_stop:
                break
        metrics = ({name: value / weighted_samples for name, value in totals.items()}
                   if weighted_samples else last_examined)
        for name in ("actor_grad_norm", "critic_grad_norm"):
            metrics.setdefault(name, torch.zeros((), device=self.device))
        with torch.no_grad():
            prediction = self._predict_values(flat)
            target_variance = returns.var(unbiased=False)
            # Explained variance is undefined for a constant target. Missing
            # telemetry is more truthful than drawing a fabricated zero.
            if bool(target_variance > 1e-12):
                metrics["explained_variance"] = 1.0 - (returns - prediction).var(unbiased=False) / target_variance
        self.rollout_updates += 1
        scalars = {"ppo_epochs_completed": epochs_completed, "ppo_minibatches": minibatches,
                   "ppo_rollout_samples": size, "ppo_early_stop": early_stop,
                   "actor_updated": minibatches > 0, "critic_updated": minibatches > 0,
                   "actor_updates": self.actor_updates, "critic_updates": self.critic_updates,
                   "rollout_updates": self.rollout_updates,
                   "lr_actor": self.learning_rates()["actor"], "lr_critic": self.learning_rates()["critic"]}
        metrics.update({key: torch.full((), float(value), device=self.device) for key, value in scalars.items()})
        self.discard_rollout()
        return {name: value.detach() for name, value in metrics.items()}

    def state_dict(self, include_replay: bool = False) -> dict[str, Any]:
        """Pending behavior samples are algorithm state and are always retained."""
        return {
            "schema_version": 1, "algorithm": self.state_tag, "actor_spec": self.spec,
            "settings": dict(self.settings), "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(), "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "gradient_updates": self.gradient_updates, "actor_updates": self.actor_updates,
            "critic_updates": self.critic_updates, "alpha_updates": 0, "target_updates": 0,
            "rollout_updates": self.rollout_updates, "samples_optimized_total": self.samples_optimized_total,
            "reward_hash": self._reward_hash,
            "pending_rollout": None if not self.pending_samples else _pack_replay(self._rollout()),
        }

    def load_state_dict(self, state: Mapping[str, Any], restore_replay: bool = True) -> bool:
        if state.get("schema_version") != 1 or state.get("algorithm") != self.state_tag:
            raise ValueError(f"Unsupported {self.algorithm.upper()} checkpoint")
        if state.get("actor_spec") != self.spec or self._settings(state["settings"]) != self.settings:
            raise ValueError("PPO checkpoint architecture/settings differ from this run")
        counters = {name: state.get(name) for name in
                    ("gradient_updates", "actor_updates", "critic_updates", "rollout_updates", "samples_optimized_total")}
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counters.values()):
            raise ValueError("Invalid PPO checkpoint counters")
        if not counters["gradient_updates"] == counters["actor_updates"] == counters["critic_updates"]:
            raise ValueError("PPO optimizer counters are inconsistent")
        if counters["samples_optimized_total"] < counters["gradient_updates"] or (
                counters["gradient_updates"] == 0 and counters["samples_optimized_total"] != 0):
            raise ValueError("PPO optimized-sample counter is inconsistent")
        if state.get("alpha_updates", 0) != 0 or state.get("target_updates", 0) != 0:
            raise ValueError("PPO checkpoint cannot contain entropy-optimizer or target-network updates")
        pending = state.get("pending_rollout")
        pending = None if pending is None else _unpack_replay(pending, self.device)
        previous_updates = self.actor_updates
        self.actor_updates = counters["actor_updates"]
        try:
            if pending is not None:
                self._validate_chunk(pending)
        finally:
            self.actor_updates = previous_updates
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        for name, value in counters.items():
            setattr(self, name, value)
        self._reward_hash = state.get("reward_hash")
        self.discard_rollout()
        # restore_replay is an off-policy option: discarding PPO behavior data
        # here would silently alter checkpoint continuation, so it is ignored.
        if pending is not None:
            self.extend(pending)
        return pending is not None


__all__ = ["PPOAgent", "generalized_advantage_estimate", "clipped_policy_loss", "clipped_value_loss"]
