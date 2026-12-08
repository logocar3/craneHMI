"""Twin Delayed DDPG for bounded continuous cart-pole voltage commands.

TD3 uses twin critics, clipped target-policy smoothing, and delayed actor and
target updates. Exploration noise belongs to collection, never to an exported
deterministic actor. Algorithm: Fujimoto et al., ICML 2018.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F
from tensordict import TensorDict
from tensordict.nn import TensorDictModule

from .algorithm_configs import TD3Config
from .offpolicy_common import ReplayAgentBase, frozen_parameters, polyak_update
from .sac import _mlp, actor_action
from .network_architectures import resolved_hidden_sizes


def td3_actor_spec(observation_dim, hidden_sizes=(128, 128), action_dim=1):
    return {
        "architecture": "deterministic_tanh_mlp_v1",
        "observation_dim": int(observation_dim), "action_dim": int(action_dim),
        "hidden_sizes": [int(size) for size in hidden_sizes],
    }


def build_td3_actor(observation_dim, action_dim=1, hidden_sizes=(128, 128), device="cpu"):
    if observation_dim < 1 or action_dim < 1 or not hidden_sizes or any(size < 1 for size in hidden_sizes):
        raise ValueError("Actor dimensions and hidden sizes must be positive")
    network = nn.Sequential(_mlp(observation_dim, action_dim, hidden_sizes), nn.Tanh()).to(device)
    return TensorDictModule(network, in_keys=["observation"], out_keys=["action"]).to(device)


def td3_actor_from_spec(spec: Mapping, device="cpu"):
    if spec.get("architecture") != "deterministic_tanh_mlp_v1":
        raise ValueError("Unsupported TD3 actor architecture")
    return build_td3_actor(int(spec["observation_dim"]), int(spec.get("action_dim", 1)),
                           tuple(spec["hidden_sizes"]), device)


def td3_actor_action(actor, observation, deterministic=True):
    """A saved TD3 actor always returns its deterministic bounded command."""
    return actor_action(actor, observation, deterministic=True)


class TwinCritics(nn.Module):
    def __init__(self, observation_dim, action_dim, hidden_sizes):
        super().__init__()
        self.networks = nn.ModuleList([_mlp(observation_dim + action_dim, 1, hidden_sizes)
                                       for _ in range(2)])

    def forward(self, observation, action):
        inputs = torch.cat((observation, action), dim=-1)
        return torch.cat([network(inputs) for network in self.networks], dim=-1)

    def first(self, observation, action):
        return self.networks[0](torch.cat((observation, action), dim=-1))


class TD3Agent(ReplayAgentBase):
    algorithm = "td3"
    config_type = TD3Config

    # ``update(protected=..., protected_fraction=...)`` mixes reservoir rows itself.
    accepts_protected_replay = True

    def __init__(self, observation_dim, config, device="cpu", seed=0, *, cuda_graphs=False):
        self._initialize_common(config, device, seed)
        self.spec = td3_actor_spec(observation_dim, resolved_hidden_sizes(self.settings, "actor"))
        self.actor = td3_actor_from_spec(self.spec, self.device)
        self.critic = TwinCritics(observation_dim, self.spec["action_dim"],
                                  resolved_hidden_sizes(self.settings, "critic")).to(self.device)
        self.actor_target = deepcopy(self.actor).requires_grad_(False)
        self.critic_target = deepcopy(self.critic).requires_grad_(False)
        self.actor_parameters = list(self.actor.parameters())
        self.critic_parameters = list(self.critic.parameters())
        rate = self.settings["learning_rate"]
        self.actor_optimizer = torch.optim.Adam(
            self.actor_parameters, lr=self.settings["actor_learning_rate"] or rate)
        self.critic_optimizer = torch.optim.Adam(
            self.critic_parameters, lr=self.settings["critic_learning_rate"] or rate)
        self.alpha_optimizer = None
        self._enable_cuda_graphs(cuda_graphs)

    @torch.no_grad()
    def collect_action(self, observation, actor=None):
        """Exploration action; ``actor`` is an optional copy on the simulator's device."""
        action = actor_action(self.actor if actor is None else actor, observation, deterministic=True)
        sigma = float(self.settings["exploration_noise"])
        if sigma:
            action = action + torch.randn_like(action) * sigma
        return action.clamp(-1.0, 1.0), {}

    @torch.no_grad()
    def on_actor_restored(self):
        """Align the target actor after a qualified curriculum actor is restored."""
        self.actor_target.load_state_dict(self.actor.state_dict())

    @torch.no_grad()
    def target_values(self, batch):
        """Bellman target: true termination stops bootstrapping, timeout does not."""
        observation = batch["next", "observation"].float()
        action = actor_action(self.actor_target, observation, deterministic=True)
        noise = torch.randn_like(action) * float(self.settings["target_policy_noise"])
        noise = noise.clamp(-float(self.settings["target_noise_clip"]),
                             float(self.settings["target_noise_clip"]))
        action = (action + noise).clamp(-1.0, 1.0)
        target_q = self.critic_target(observation, action).min(dim=-1, keepdim=True).values
        reward = batch["next", "reward"].float()
        terminated = batch["next", "terminated"].bool()
        return reward + float(self.settings["gamma"]) * (~terminated).to(reward.dtype) * target_q

    def update(self, batch=None, *, protected=None, protected_fraction=0.0):
        """One critic update; every ``policy_update_interval``-th also updates the actor and targets.

        With CUDA graph updates enabled, sampling, protected mixing, relabeling
        and the whole step replay as one recorded graph (``cuda_graph_update``);
        otherwise the same ``_optimize`` runs eagerly.
        """
        if batch is None and self._graph is not None:
            metrics = self._graph.update(protected, protected_fraction)
            if metrics is not None:
                return metrics
        if batch is None and protected is not None:
            from .protection_replay import mixed_batch
            batch = mixed_batch(self, protected, protected_fraction)
        batch = self._batch(batch, relabel=False)
        due = self._due()
        metrics = self._optimize(batch, *due, anchor=self.actor_regularizer)
        self._commit(*due)
        metrics.update(self._counter_metrics(*due, *due))
        return metrics

    def _due(self):
        """(actor_due,): the actor and both targets update every policy_update_interval steps."""
        return ((self.gradient_updates + 1) % self.settings["policy_update_interval"] == 0,)

    def _optimize(self, batch, actor_due, anchor=None):
        """Device side of one update; no host synchronization or bookkeeping (graph-recordable)."""
        batch = self._relabel(batch)
        observation, action = batch["observation"].float(), batch["action"].float()
        target = self.target_values(batch)
        values = self.critic(observation, action)
        critic_loss = F.mse_loss(values[:, :1], target) + F.mse_loss(values[:, 1:], target)
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_norm = self._gradient_norm(self.critic_parameters)
        self.critic_optimizer.step()
        actor_norm = torch.zeros((), device=self.device)
        with frozen_parameters(self.critic), torch.set_grad_enabled(actor_due):
            policy_action = actor_action(self.actor, observation, deterministic=True)
            actor_loss = -self.critic.first(observation, policy_action).mean()
            regularization = anchor() if actor_due and anchor is not None else None
            if regularization is not None:
                actor_loss = actor_loss + regularization
            if actor_due:
                actor_loss.backward()
                actor_norm = self._gradient_norm(self.actor_parameters)
                self.actor_optimizer.step()
        if actor_due:
            polyak_update(self.actor, self.actor_target, self.settings["tau"])
            polyak_update(self.critic, self.critic_target, self.settings["tau"])
        return {
            "loss_actor": actor_loss.detach(), "actor_q_loss": actor_loss.detach(),
            "loss_qvalue": critic_loss.detach(), "actor_grad_norm": actor_norm,
            "critic_grad_norm": critic_norm, "q_mean": values.mean().detach(),
            "q_std": values.std(unbiased=False).detach(),
        }

    def _commit(self, actor_due):
        """Advance host counters after one update; return the host-known scalar metrics."""
        self.actor_updates += int(actor_due)
        self.target_updates += int(actor_due)
        self.gradient_updates += 1
        return self._counter_values(actor_due, actor_due)

    def state_dict(self, include_replay=False):
        return {
            **self._common_state(include_replay),
            "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
            "actor_target": self.actor_target.state_dict(), "critic_target": self.critic_target.state_dict(),
        }

    def load_state_dict(self, state, restore_replay=True):
        self._validate_state(state)
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.actor_target.load_state_dict(state["actor_target"])
        self.critic_target.load_state_dict(state["critic_target"])
        return self._restore_common(state, restore_replay)


__all__ = ["TD3Agent", "TwinCritics", "td3_actor_spec", "build_td3_actor",
           "td3_actor_from_spec", "td3_actor_action"]
