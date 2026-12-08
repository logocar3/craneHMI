"""D3PO: Decomposed, Diversity-Driven Policy Optimization for vector rewards.

Ambadkar, Panda, Kale, Dodge and Verma, "Preference Conditioned Multi-Objective
Reinforcement Learning: Decomposed, Diversity-Driven Policy Optimization",
arXiv:2602.07764 (https://ambadkar.com/d3po/).

One preference-conditioned policy pi(a | s, w) learns the whole trade-off
between the reward objectives (``reward.objectives``); w lies on the simplex
and is resampled for every episode. Relative to PPO:

* the value network V(s, w) has one head per objective, trained on unweighted
  per-objective returns, and GAE runs independently per objective;
* late-stage weighting: each objective's clipped surrogate uses its own
  (per-objective normalized) advantage and only then is weighted by w,
  ``L_actor = -sum_i w_i L_clip^(i) - beta H + lambda_div L_div``,
  so conflicting objectives do not cancel inside the clip;
* a scaled diversity term ``L_div = E[(KL(pi(.|s,w) || pi(.|s,w')) - alpha |w - w'|_1)^2]``
  with a nearby preference w' (Gaussian perturbation projected back onto the
  simplex) makes nearby preferences give proportionally different behaviour.

Rewards stay scalar in the environment and in replay: each objective is
scored from the stored measurements when a rollout is optimized, exactly like
PPO's fresh scalar reward. Exported/evaluated actors take a plain observation
and act with the fixed ``evaluation_preference`` (equal weights by default).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import InteractionType, NormalParamExtractor, TensorDictModule
from torchrl.data import Bounded
from torchrl.modules import ProbabilisticActor, TanhNormal

from .network_architectures import resolved_hidden_sizes
from .ppo import PPOAgent, clipped_value_loss, generalized_advantage_estimate
from .sac import _BoundedNormalParams, _mlp

ARCHITECTURE = "torchrl_tanh_normal_preference_mlp_v1"


class AppendPreference(nn.Module):
    """Give the policy network its preference input.

    An input that already carries ``[observation, w]`` passes unchanged (the
    learner conditions on sampled preferences); a plain observation gets the
    fixed evaluation preference appended (evaluation, export, hardware).
    """

    def __init__(self, observation_dim: int, preference: Sequence[float]):
        super().__init__()
        self.observation_dim = int(observation_dim)
        self.register_buffer("preference", torch.as_tensor([float(item) for item in preference]),
                             persistent=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        width = values.shape[-1]
        if width == self.observation_dim + self.preference.numel():
            return values
        if width != self.observation_dim:
            raise ValueError(f"D3PO actor expects {self.observation_dim} observations "
                             f"(or {self.observation_dim + self.preference.numel()} with a preference), got {width}")
        preference = self.preference.to(dtype=values.dtype).expand(*values.shape[:-1], -1)
        return torch.cat((values, preference), dim=-1)


def preference_actor_spec(observation_dim: int, objectives: Sequence[str], preference: Sequence[float],
                          hidden_sizes: Sequence[int], action_dim: int = 1, *, scale_mode: str = "softplus",
                          log_std_min: float = -5.0, log_std_max: float = 2.0) -> dict[str, Any]:
    if scale_mode not in ("softplus", "bounded_log_std"):
        raise ValueError("Unsupported actor scale mode")
    if len(objectives) != len(preference) or len(objectives) < 1:
        raise ValueError("D3PO needs one preference weight per objective")
    result = {"architecture": ARCHITECTURE, "observation_dim": int(observation_dim),
              "action_dim": int(action_dim), "hidden_sizes": [int(size) for size in hidden_sizes],
              "objectives": [str(name) for name in objectives],
              "preference": [float(weight) for weight in preference], "scale_mode": scale_mode}
    if scale_mode == "bounded_log_std":
        result.update(log_std_min=float(log_std_min), log_std_max=float(log_std_max))
    return result


def preference_actor_from_spec(spec: Mapping[str, Any], device: str | torch.device = "cpu") -> ProbabilisticActor:
    if spec.get("architecture") != ARCHITECTURE:
        raise ValueError("Not a D3PO actor specification")
    observation_dim, action_dim = int(spec["observation_dim"]), int(spec.get("action_dim", 1))
    preference = [float(weight) for weight in spec["preference"]]
    hidden = tuple(int(size) for size in spec["hidden_sizes"])
    if observation_dim < 1 or action_dim < 1 or not hidden or any(size < 1 for size in hidden) or not preference:
        raise ValueError("D3PO actor dimensions must be positive")
    mode = spec.get("scale_mode", "softplus")
    if mode == "softplus":
        extractor = NormalParamExtractor()
    elif mode == "bounded_log_std":
        extractor = _BoundedNormalParams(float(spec["log_std_min"]), float(spec["log_std_max"]))
    else:
        raise ValueError("Unsupported actor scale mode")
    network = nn.Sequential(AppendPreference(observation_dim, preference),
                            _mlp(observation_dim + len(preference), 2 * action_dim, hidden), extractor).to(device)
    module = TensorDictModule(network, in_keys=["observation"], out_keys=["loc", "scale"])
    return ProbabilisticActor(
        module=module, in_keys=["loc", "scale"], out_keys=["action"],
        spec=Bounded(-1.0, 1.0, shape=(action_dim,), device=device),
        distribution_class=TanhNormal,
        distribution_kwargs={"low": -1.0, "high": 1.0, "tanh_loc": False},
        default_interaction_type=InteractionType.RANDOM, return_log_prob=False,
    ).to(device)


def project_to_simplex(values: torch.Tensor) -> torch.Tensor:
    """Clip negative weights and renormalize; an all-zero row becomes uniform."""
    values = values.clamp_min(0.0)
    total = values.sum(-1, keepdim=True)
    uniform = torch.full_like(values, 1.0 / values.shape[-1])
    return torch.where(total > 1e-12, values / total.clamp_min(1e-12), uniform)


def normal_kl(loc: torch.Tensor, scale: torch.Tensor, other_loc: torch.Tensor,
              other_scale: torch.Tensor) -> torch.Tensor:
    """KL(N(loc, scale) || N(other_loc, other_scale)) summed over action dimensions.

    tanh is a bijection, so the KL of the squashed TanhNormal policies equals
    the KL of their Gaussian bases.
    """
    variance, other_variance = scale.square(), other_scale.square()
    value = (torch.log(other_scale / scale) + (variance + (loc - other_loc).square()) / (2 * other_variance) - 0.5)
    return value.sum(-1)


def d3po_policy_loss(log_probability: torch.Tensor, old_log_probability: torch.Tensor,
                     advantages: torch.Tensor, preference: torch.Tensor, clip_epsilon: float):
    """Late-stage weighting: per-objective clipped surrogates, then the w-weighted sum.

    ``advantages`` and ``preference`` have shape [batch, objectives]; the log
    probabilities [batch, 1]. Returns (negative weighted surrogate, approximate
    KL, clip fraction, per-objective surrogates).
    """
    log_ratio = log_probability - old_log_probability
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1.0 - float(clip_epsilon), 1.0 + float(clip_epsilon))
    surrogate = torch.minimum(ratio * advantages, clipped * advantages)          # [batch, d]
    loss = -(preference * surrogate).sum(-1).mean()
    approximate_kl = ((ratio - 1.0) - log_ratio).mean()
    clip_fraction = ((ratio - 1.0).abs() > float(clip_epsilon)).float().mean()
    return loss, approximate_kl, clip_fraction, surrogate.mean(0)


class D3POAgent(PPOAgent):
    """PPO-Clip with a preference-conditioned actor and a multi-head value network."""

    algorithm = "d3po"
    state_tag = "PyTorch D3PO"

    def __init__(self, observation_dim: int, config: Any, device: str | torch.device = "cpu",
                 seed: int = 0, *, objectives: Sequence[str] = ("objective1", "objective2")):
        objectives = tuple(str(name) for name in objectives)
        if len(objectives) < 2:
            raise ValueError("D3PO needs at least two reward objectives")
        self.objectives = objectives
        self.value_heads = len(objectives)
        super().__init__(observation_dim, config, device, seed)
        settings = self.settings
        self.evaluation_preference = self._config_class()(**settings).preference_for(len(objectives))
        self.spec = preference_actor_spec(observation_dim, objectives, self.evaluation_preference,
                                          resolved_hidden_sizes(settings, "actor"),
                                          scale_mode=settings["actor_scale_mode"],
                                          log_std_min=settings["log_std_min"], log_std_max=settings["log_std_max"])
        torch.manual_seed(self.seed)
        self.actor = preference_actor_from_spec(self.spec, self.device)
        self.critic = _mlp(observation_dim + self.value_heads, self.value_heads,
                           resolved_hidden_sizes(settings, "critic")).to(self.device)
        self.actor_parameters = list(self.actor.parameters())
        self.critic_parameters = list(self.critic.parameters())
        rate = settings["learning_rate"]
        self.actor_optimizer = torch.optim.Adam(self.actor_parameters,
            lr=settings["actor_learning_rate"] or rate, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(self.critic_parameters,
            lr=settings["critic_learning_rate"] or rate, eps=1e-5)
        self._network = self.actor.module[0].module      # [preference input, MLP, parameter head]
        self._preferences: torch.Tensor | None = None    # current w of each training environment

    # ---- preferences -----------------------------------------------------
    def _floor(self) -> torch.Tensor:
        """Guaranteed minimum weight of each objective (zeros without preference_floor)."""
        floor = self.settings.get("preference_floor")
        values = [0.0] * self.value_heads if floor is None else [float(item) for item in floor]
        return torch.tensor(values, device=self.device)

    def _with_floor(self, free: torch.Tensor) -> torch.Tensor:
        """Map a point of the simplex onto the part of it above the floor."""
        floor = self._floor()
        return floor + (1.0 - floor.sum()) * free

    def sample_preferences(self, count: int) -> torch.Tensor:
        concentration = torch.full((count, self.value_heads), float(self.settings["preference_concentration"]),
                                   device=self.device)
        return self._with_floor(project_to_simplex(torch.distributions.Dirichlet(concentration).sample()))

    def current_preferences(self, count: int) -> torch.Tensor:
        if self._preferences is None or self._preferences.shape[0] != count:
            self._preferences = self.sample_preferences(count)
        return self._preferences

    def episodes_ended(self, done: torch.Tensor) -> None:
        """Resample w for every environment whose episode just ended."""
        if self._preferences is None:
            return
        mask = done.reshape(-1).to(device=self.device, dtype=torch.bool)
        if mask.shape[0] != self._preferences.shape[0]:
            raise ValueError("D3PO episode flags do not match the number of environments")
        fresh = self.sample_preferences(mask.shape[0])
        self._preferences = torch.where(mask[:, None], fresh, self._preferences)

    def _nearby(self, preference: torch.Tensor) -> torch.Tensor:
        floor = self._floor()
        free = (preference - floor) / max(float(1.0 - floor.sum()), 1e-6)
        noise = float(self.settings["preference_noise"]) * torch.randn_like(preference)
        return self._with_floor(project_to_simplex(free + noise))

    @staticmethod
    def _log_probability(distribution, action: torch.Tensor) -> torch.Tensor:
        # A sample can round to exactly +-1 in float32, where the tanh density is infinite;
        # evaluate just inside the bounds (identically for behaviour and current policy).
        return PPOAgent._log_probability(distribution, action.clamp(-1.0 + 1e-6, 1.0 - 1e-6))

    @staticmethod
    def conditioned(observation: torch.Tensor, preference: torch.Tensor) -> torch.Tensor:
        return torch.cat((observation, preference.to(observation.dtype)), dim=-1)

    def _parameters(self, observation: torch.Tensor, preference: torch.Tensor):
        return self._network(self.conditioned(observation, preference))

    @staticmethod
    def _policy(location: torch.Tensor, scale: torch.Tensor):
        # The same distribution the ProbabilisticActor builds (distribution_kwargs above).
        return TanhNormal(location, scale, low=-1.0, high=1.0, tanh_loc=False)

    # ---- acting ------------------------------------------------------------
    @torch.no_grad()
    def collect_action(self, observation: torch.Tensor, actor=None):
        """Act with each environment's own preference (``actor`` is ignored: the
        preference-conditioned learner always acts)."""
        observation = observation.to(self.device)
        preference = self.current_preferences(observation.shape[0])
        distribution = self._policy(*self._parameters(observation, preference))
        action = distribution.sample()
        return action, {
            "old_log_prob": self._log_probability(distribution, action),
            "state_value": self.critic(self.conditioned(observation, preference)),
            "preference": preference.clone(),
            "behavior_policy_version": torch.full((*observation.shape[:-1], 1), self.actor_updates,
                                                    dtype=torch.int64, device=self.device),
        }

    def value(self, observation: torch.Tensor, preference: torch.Tensor | None = None) -> torch.Tensor:
        observation = observation.to(self.device)
        if preference is None:
            preference = torch.as_tensor(self.evaluation_preference, device=self.device).expand(
                *observation.shape[:-1], -1)
        return self.critic(self.conditioned(observation, preference.to(self.device)))

    # ---- rollout ------------------------------------------------------------
    def _validate_extra(self, transitions: TensorDictBase) -> None:
        preference = transitions.get("preference", None)
        shape = (*transitions.batch_size, self.value_heads)
        if preference is None or preference.shape != shape:
            raise ValueError(f"D3PO rollout field 'preference' must have shape {shape}")
        if not bool(torch.isfinite(preference).all()) or bool((preference < 0).any()):
            raise ValueError("D3PO rollout preferences must be finite and nonnegative")

    def set_reward_config(self, reward, simulator, history_length: int = 16, *, history_steps: int = 16) -> None:
        from .rewards import RewardFunction
        function = reward if isinstance(reward, RewardFunction) else RewardFunction(reward)
        names = function.config.objective_names
        if len(names) != self.value_heads:
            raise ValueError(f"D3PO was built for {self.value_heads} reward objectives "
                             f"({', '.join(self.objectives)}); this reward has {len(names)}")
        super().set_reward_config(function, simulator, history_length, history_steps=history_steps)

    def _vector_rewards(self, rollout: TensorDictBase) -> torch.Tensor:
        if self._reward_function is None:
            raise RuntimeError("D3PO scores its reward objectives at update time; call set_reward_config first")
        from .rewards import relabel_batch_vector_rewards
        return relabel_batch_vector_rewards(rollout, self._reward_function, self._reward_simulator,
                                            self._reward_history_length).to(rollout["state_value"].dtype)

    def _prepare_rollout(self, rollout: TensorDictBase):
        rewards = self._vector_rewards(rollout)                               # [T, E, d]
        preference = rollout["preference"]
        old_value = rollout["state_value"]
        next_value = self.critic(self.conditioned(rollout["next", "observation"], preference))
        width = (*rewards.shape[:-1], self.value_heads)
        advantages, returns = generalized_advantage_estimate(
            rewards, old_value, next_value,
            rollout["next", "terminated"].expand(width), rollout["next", "done"].expand(width),
            gamma=self.settings["gamma"], gae_lambda=self.settings["gae_lambda"])
        self._last_objective_returns = rewards.reshape(-1, self.value_heads).mean(0)
        advantages = advantages.reshape(-1, self.value_heads)
        if self.settings["normalize_advantage"] and advantages.shape[0] > 1:
            # Per objective: each column has its own scale before w weights it.
            centred = advantages - advantages.mean(0)
            if self.settings["advantage_scale"] == "return":
                scale = returns.reshape(-1, self.value_heads).std(0, unbiased=False)
            else:
                scale = advantages.std(0, unbiased=False)
            advantages = centred / (scale + 1e-8)
        return (rollout.reshape(-1), advantages, returns.reshape(-1, self.value_heads),
                old_value.reshape(-1, self.value_heads))

    def _minibatch_losses(self, batch, advantages, returns, old_values):
        observation, preference = batch["observation"], batch["preference"]
        location, scale = self._parameters(observation, preference)
        distribution = self._policy(location, scale)
        log_probability = self._log_probability(distribution, batch["action"])
        policy_loss, approximate_kl, clip_fraction, surrogates = d3po_policy_loss(
            log_probability, batch["old_log_prob"], advantages, preference, self.settings["clip_epsilon"])
        entropy = -self._log_probability(distribution, distribution.rsample()).mean()
        entropy_loss = -float(self.settings["entropy_coefficient"]) * entropy
        # Diversity: KL to a nearby preference should equal alpha * |w - w'|_1.
        nearby = self._nearby(preference)
        other_location, other_scale = self._parameters(observation, nearby)
        divergence = normal_kl(location, scale, other_location, other_scale)
        target = float(self.settings["diversity_scale"]) * (preference - nearby).abs().sum(-1)
        diversity = (divergence - target).square().mean()
        diversity_loss = float(self.settings["diversity_coefficient"]) * diversity
        actor_loss = policy_loss + entropy_loss + diversity_loss
        values = self.critic(self.conditioned(observation, preference))
        value_loss = clipped_value_loss(values, old_values, returns, self.settings["value_clip"])
        weighted_value = float(self.settings["value_coefficient"]) * value_loss
        result = {"loss_actor": actor_loss, "actor_policy_loss": policy_loss,
                  "actor_entropy_loss": entropy_loss, "entropy": entropy,
                  "actor_diversity_loss": diversity_loss, "d3po_diversity_kl": divergence.mean(),
                  "d3po_diversity_target": target.mean(),
                  "loss_value": value_loss, "value_loss_weighted": weighted_value,
                  "ppo_approx_kl": approximate_kl, "ppo_clip_fraction": clip_fraction}
        for index, name in enumerate(self.objectives):
            result[f"d3po_surrogate/{name}"] = surrogates[index]
        return result

    def _predict_values(self, flat: TensorDictBase) -> torch.Tensor:
        return self.critic(self.conditioned(flat["observation"], flat["preference"]))

    def update(self, *, force: bool = False) -> dict[str, torch.Tensor]:
        self._last_objective_returns = None
        metrics = super().update(force=force)
        if self._last_objective_returns is not None:
            for index, name in enumerate(self.objectives):
                metrics[f"d3po_reward/{name}"] = self._last_objective_returns[index].detach()
        return metrics

    # ---- checkpoints ----------------------------------------------------
    def state_dict(self, include_replay: bool = False) -> dict[str, Any]:
        state = super().state_dict(include_replay)
        state["objectives"] = list(self.objectives)
        state["preferences"] = None if self._preferences is None else self._preferences.detach().cpu().clone()
        return state

    def load_state_dict(self, state: Mapping[str, Any], restore_replay: bool = True) -> bool:
        if list(state.get("objectives", ())) != list(self.objectives):
            raise ValueError("D3PO checkpoint objectives differ from this run's reward objectives")
        preferences = state.get("preferences")
        if preferences is not None:
            preferences = torch.as_tensor(preferences, dtype=torch.float32)
            if (preferences.ndim != 2 or preferences.shape[1] != self.value_heads or
                    not bool(torch.isfinite(preferences).all())):
                raise ValueError("Invalid D3PO checkpoint preferences")
        restored = super().load_state_dict(state, restore_replay)
        self._preferences = None if preferences is None else preferences.to(self.device)
        return restored


__all__ = ["D3POAgent", "AppendPreference", "preference_actor_spec", "preference_actor_from_spec",
           "project_to_simplex", "normal_kl", "d3po_policy_loss", "ARCHITECTURE"]
