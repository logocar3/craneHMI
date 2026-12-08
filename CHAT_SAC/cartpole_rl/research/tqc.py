"""Truncated Quantile Critics for continuous voltage control.

The target pools all target-critic quantiles, sorts them, and discards the
configured upper tail. Every current critic is fitted to the retained target
distribution by quantile Huber regression. The actor uses the mean of all
current critics and quantiles, without that target truncation.

Algorithm: Kuznetsov et al., ICML 2020. Replay, measured-history reward
relabeling and immutable policy snapshots follow the surrounding application.
"""

from __future__ import annotations

from copy import deepcopy
import math

import torch
from torch import nn
from tensordict import TensorDict

from .algorithm_configs import TQCConfig
from .offpolicy_common import ReplayAgentBase, frozen_parameters, polyak_update
from .sac import _mlp, actor_action, actor_from_spec, actor_spec
from .network_architectures import resolved_hidden_sizes


class QuantileCritics(nn.Module):
    """Independent critics, each returning fixed quantile-index predictions."""

    def __init__(self, observation_dim, action_dim, hidden_sizes, num_critics, num_quantiles):
        super().__init__()
        self.networks = nn.ModuleList([
            _mlp(observation_dim + action_dim, num_quantiles, hidden_sizes)
            for _ in range(num_critics)
        ])
        self.num_critics, self.num_quantiles = int(num_critics), int(num_quantiles)

    def forward(self, observation, action):
        values = torch.cat((observation, action), dim=-1)
        return torch.stack([network(values) for network in self.networks], dim=1)


def truncate_target_quantiles(quantiles, drop_per_net):
    """Pool then truncate the upper tail, never truncate each critic separately."""
    if quantiles.ndim != 3:
        raise ValueError("Target quantiles must have shape [batch, critics, quantiles]")
    if isinstance(drop_per_net, bool) or not isinstance(drop_per_net, int):
        raise ValueError("drop_per_net must be an integer")
    count, width = quantiles.shape[1:]
    if not 0 <= drop_per_net < width:
        raise ValueError("Truncation must retain at least one quantile per critic on average")
    keep = count * (width - drop_per_net)
    return quantiles.flatten(1).sort(dim=-1).values[:, :keep]


def quantile_huber_loss(predicted, targets, kappa=1.0):
    """Pairwise quantile regression, averaged over batch, nets and both axes."""
    if predicted.ndim != 3 or targets.ndim != 2 or predicted.shape[0] != targets.shape[0]:
        raise ValueError("Expected predictions [B,N,M] and targets [B,K]")
    if not predicted.shape[-1] or not targets.shape[-1]:
        raise ValueError("Quantile distributions cannot be empty")
    if isinstance(kappa, bool) or not math.isfinite(float(kappa)) or kappa <= 0:
        raise ValueError("Quantile Huber kappa must be positive and finite")
    delta = targets[:, None, None, :] - predicted[..., None]
    magnitude = delta.abs()
    huber = torch.where(magnitude <= kappa, 0.5 * delta.square(),
                         kappa * (magnitude - 0.5 * kappa))
    quantile_count = predicted.shape[-1]
    taus = ((torch.arange(quantile_count, device=predicted.device, dtype=predicted.dtype) + 0.5)
            / quantile_count).reshape(1, 1, quantile_count, 1)
    weights = (taus - (delta.detach() < 0).to(predicted.dtype)).abs()
    return (weights * huber / kappa).mean()


class TQCAgent(ReplayAgentBase):
    algorithm = "tqc"
    config_type = TQCConfig

    def __init__(self, observation_dim, config, device="cpu", seed=0):
        self._initialize_common(config, device, seed)
        self.spec = actor_spec(
            observation_dim, resolved_hidden_sizes(self.settings, "actor"),
            scale_mode=self.settings["actor_scale_mode"],
            log_std_min=self.settings["log_std_min"], log_std_max=self.settings["log_std_max"],
        )
        self.actor = actor_from_spec(self.spec, self.device)
        self.critic = QuantileCritics(
            observation_dim, self.spec["action_dim"], resolved_hidden_sizes(self.settings, "critic"),
            self.settings["num_critics"], self.settings["num_quantiles"],
        ).to(self.device)
        self.critic_target = deepcopy(self.critic).requires_grad_(False)
        self.actor_parameters = list(self.actor.parameters())
        self.critic_parameters = list(self.critic.parameters())
        rate = self.settings["learning_rate"]
        self.actor_optimizer = torch.optim.Adam(
            self.actor_parameters, lr=self.settings["actor_learning_rate"] or rate)
        self.critic_optimizer = torch.optim.Adam(
            self.critic_parameters, lr=self.settings["critic_learning_rate"] or rate)
        self.log_alpha = nn.Parameter(
            torch.tensor(math.log(float(self.settings["alpha_init"])), device=self.device),
            requires_grad=not self.settings["fixed_alpha"],
        )
        self.alpha_optimizer = None if self.settings["fixed_alpha"] else torch.optim.Adam(
            [self.log_alpha], lr=self.settings["alpha_learning_rate"] or rate)
        self._bound_alpha()

    @property
    def alpha(self):
        return self.log_alpha.detach().exp()

    @property
    def target_entropy(self):
        value = self.settings["target_entropy"]
        return -float(self.spec["action_dim"]) if value == "auto" else float(value)

    @torch.no_grad()
    def _bound_alpha(self):
        minimum, maximum = self.settings["min_alpha"], self.settings["max_alpha"]
        if minimum is not None or maximum is not None:
            self.log_alpha.clamp_(
                min=None if minimum is None else math.log(float(minimum)),
                max=None if maximum is None else math.log(float(maximum)),
            )

    def _sample(self, observation):
        td = TensorDict({"observation": observation}, batch_size=observation.shape[:-1],
                        device=observation.device)
        distribution = self.actor.get_dist(td)
        action = distribution.rsample()
        log_probability = distribution.log_prob(action).reshape(observation.shape[0], -1).sum(-1, keepdim=True)
        return action, log_probability

    @torch.no_grad()
    def collect_action(self, observation):
        return actor_action(self.actor, observation), {}

    @torch.no_grad()
    def target_quantiles(self, batch, alpha=None):
        """Truncated distributional TD target with timeout bootstrapping."""
        alpha = self.alpha if alpha is None else alpha
        observation = batch["next", "observation"].float()
        action, log_probability = self._sample(observation)
        distribution = self.critic_target(observation, action)
        retained = truncate_target_quantiles(
            distribution, self.settings["top_quantiles_to_drop_per_net"])
        next_values = retained - alpha * log_probability
        reward = batch["next", "reward"].float()
        terminated = batch["next", "terminated"].bool()
        return reward + float(self.settings["gamma"]) * (~terminated).to(reward.dtype) * next_values

    def update(self, batch=None):
        batch = self._batch(batch)
        observation, action = batch["observation"].float(), batch["action"].float()
        alpha = self.alpha.clone()
        targets = self.target_quantiles(batch, alpha)
        predicted = self.critic(observation, action)
        critic_loss = quantile_huber_loss(predicted, targets, self.settings["quantile_huber_kappa"])
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        if self.alpha_optimizer is not None:
            self.alpha_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_norm = self._gradient_norm(self.critic_parameters)
        self.critic_optimizer.step()
        next_update = self.gradient_updates + 1
        actor_due = next_update % self.settings["policy_update_interval"] == 0
        alpha_due = actor_due and self.alpha_optimizer is not None
        target_due = next_update % self.settings["target_update_interval"] == 0
        actor_norm = alpha_norm = torch.zeros((), device=self.device)
        with frozen_parameters(self.critic), torch.set_grad_enabled(actor_due):
            policy_action, log_probability = self._sample(observation)
            # The actor uses all current quantiles; upper-tail truncation is
            # applied only to the critic's Bellman target distribution.
            policy_q = self.critic(observation, policy_action).mean(dim=(1, 2), keepdim=False).unsqueeze(-1)
            actor_q_loss = -policy_q.mean()
            actor_entropy_loss = (alpha * log_probability).mean()
            actor_loss = actor_q_loss + actor_entropy_loss
            anchor = self._actor_regularization() if actor_due else None
            if anchor is not None:
                actor_loss = actor_loss + anchor
            if actor_due:
                actor_loss.backward()
                actor_norm = self._gradient_norm(self.actor_parameters)
                self.actor_optimizer.step()
                self.actor_updates += 1
        alpha_loss = -(self.log_alpha * (log_probability.detach() + self.target_entropy)).mean()
        if alpha_due:
            alpha_loss.backward()
            alpha_norm = self._gradient_norm([self.log_alpha])
            self.alpha_optimizer.step()
            self.alpha_updates += 1
            self._bound_alpha()
        if target_due:
            polyak_update(self.critic, self.critic_target, self.settings["tau"])
            self.target_updates += 1
        self.gradient_updates = next_update
        return {
            "loss_actor": actor_loss.detach(), "loss_qvalue": critic_loss.detach(),
            "loss_alpha": alpha_loss.detach(), "actor_q_loss": actor_q_loss.detach(),
            "actor_entropy_loss": actor_entropy_loss.detach(), "actor_alpha": alpha,
            "entropy": -log_probability.detach().mean(), "alpha": self.alpha,
            "actor_grad_norm": actor_norm, "critic_grad_norm": critic_norm, "alpha_grad_norm": alpha_norm,
            "q_mean": predicted.mean().detach(), "q_std": predicted.std(unbiased=False).detach(),
            **self._counter_metrics(actor_due, target_due, alpha_due),
        }

    def state_dict(self, include_replay=False):
        return {
            **self._common_state(include_replay),
            "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(), "log_alpha": self.log_alpha.detach().clone(),
        }

    def load_state_dict(self, state, restore_replay=True):
        self._validate_state(state)
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.critic_target.load_state_dict(state["critic_target"])
        log_alpha = state["log_alpha"]
        if not torch.is_tensor(log_alpha) or log_alpha.numel() != 1 or not torch.isfinite(log_alpha).all():
            raise ValueError("TQC checkpoint entropy temperature is invalid")
        with torch.no_grad():
            self.log_alpha.copy_(log_alpha.reshape(()))
        self._bound_alpha()
        return self._restore_common(state, restore_replay)


__all__ = ["TQCAgent", "QuantileCritics", "truncate_target_quantiles", "quantile_huber_loss"]
