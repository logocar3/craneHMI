"""Finite-horizon SAC with separate cost critics and ordered refinement.

This is an experimental constrained/epsilon-lexicographic SAC implementation,
inspired by lexicographic policy optimization (Skalse et al., IJCAI 2022) and
SAC-Lagrangian. It is not a reproduction of their convergence theorem. Neural
cost estimates, stochastic exploration and local gradient projections cannot
guarantee zero violations on future trajectories. The runner's independent
all-samples feasibility admission and frozen-priority limits are essential.

Each signal has two independent critics: one dense reward and five costs.
The costs are final-window angle/position violations and normalized x/phi/u
costs, in that order. Costs have no entropy bonus. All targets stop at the
finite task horizon, including time-limit truncation. The actor needs the
remaining-time information provided by this mode's observation configuration.

References:
https://ijcai.org/proceedings/2022/476
https://omnisafe.readthedocs.io/en/latest/start/algo.html
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math

import torch
from torch import nn
from tensordict import TensorDict

from .algorithm_configs import SACConfig
from .multiobjective_config import COST_NAMES, MultiobjectiveConfig
from .offpolicy_common import ReplayAgentBase, frozen_parameters, polyak_update
from .sac import _mlp, actor_action, actor_from_spec, actor_spec
from .network_architectures import resolved_hidden_sizes


class MultiObjectiveTwinCritics(nn.Module):
    """Two independent networks per signal, returning [batch, twin, signal]."""

    def __init__(self, observation_dim, action_dim, hidden_sizes):
        super().__init__()
        self.networks = nn.ModuleList([
            nn.ModuleList([_mlp(observation_dim + action_dim, 1, hidden_sizes) for _ in range(2)])
            for _ in range(1 + len(COST_NAMES))
        ])

    def forward(self, observation, action):
        values = torch.cat((observation, action), dim=-1)
        return torch.stack([torch.cat([network(values) for network in pair], dim=-1)
                            for pair in self.networks], dim=-1)


def pessimistic_values(predictions):
    """Reward uses the lower twin; each nonnegative cost uses the higher twin."""
    if predictions.ndim != 3 or predictions.shape[1:] != (2, 1 + len(COST_NAMES)):
        raise ValueError("Expected critic predictions with shape [batch, 2, 6]")
    reward = predictions[:, :, :1].min(dim=1).values
    costs = predictions[:, :, 1:].max(dim=1).values.clamp_min(0.0)
    return reward, costs


def finite_horizon_targets(rewards, costs, done, next_predictions,
                           next_log_probability, alpha, gamma, cost_gamma=1.0):
    """Build independent reward/cost TD targets; neither crosses a reset."""
    if costs.ndim != 2 or costs.shape[1] != len(COST_NAMES):
        raise ValueError("Expected five nonnegative cost labels per transition")
    batch = costs.shape[0]
    if any(value.shape != (batch, 1) for value in (rewards, done, next_log_probability)):
        raise ValueError("Rewards, done and log probabilities must have shape [batch, 1]")
    next_reward, next_costs = pessimistic_values(next_predictions)
    continuation = (~done.bool()).to(rewards.dtype)
    reward_targets = rewards + float(gamma) * continuation * (next_reward - alpha * next_log_probability)
    cost_targets = costs + float(cost_gamma) * continuation * next_costs
    return torch.cat((reward_targets, cost_targets), dim=-1)


@torch.no_grad()
def project_halfspaces(proposal, gradients, *, iterations=20, tolerance=1e-8):
    """Project an actual parameter step into g_i dot step <= 0 halfspaces.

    Dykstra's algorithm handles the intersection, including conflicting
    normals. Every constraint contains the zero step. If finite iterations
    leave a positive residual above tolerance, choose that feasible zero step
    instead of committing a step that violates a protected local constraint.
    This is a first-order critic-estimated restriction, not physical safety.
    """
    if proposal.ndim != 1 or gradients.ndim != 2 or gradients.shape[1] != proposal.numel():
        raise ValueError("Expected proposal [parameters] and gradients [constraints, parameters]")
    if gradients.device != proposal.device or gradients.dtype != proposal.dtype:
        raise ValueError("Projection proposal and gradients must share device and dtype")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("Projection iterations must be a positive integer")
    if isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Projection tolerance must be finite and nonnegative")
    if not torch.isfinite(proposal).all() or not torch.isfinite(gradients).all():
        raise ValueError("Cannot project a non-finite optimizer step or constraint gradient")
    zero = proposal.new_zeros(())
    if gradients.shape[0] == 0:
        return proposal.clone(), {"projection_distance": zero, "projection_max_violation": zero,
                                  "projection_fallback": zero, "projection_constraints": zero}
    norms = torch.linalg.vector_norm(gradients, dim=-1, keepdim=True)
    normals = torch.where(norms > 0, gradients / norms.clamp_min(torch.finfo(proposal.dtype).tiny),
                          torch.zeros_like(gradients))
    corrections = torch.zeros_like(normals)
    projected = proposal.clone()
    for _ in range(iterations):
        for index in range(normals.shape[0]):
            shifted = projected + corrections[index]
            updated = shifted - (shifted * normals[index]).sum().clamp_min(0.0) * normals[index]
            corrections[index] = shifted - updated
            projected = updated
    violation = (normals @ projected).clamp_min(0.0).max()
    fallback = (~torch.isfinite(projected).all()) | (violation > tolerance)
    projected = torch.where(fallback, torch.zeros_like(projected), projected)
    return projected, {
        "projection_distance": torch.linalg.vector_norm(proposal - projected),
        "projection_max_violation": (normals @ projected).clamp_min(0.0).max(),
        "projection_fallback": fallback.to(proposal.dtype),
        "projection_constraints": (norms[:, 0] > 0).sum().to(proposal.dtype),
    }


def _flat_values(parameters):
    return torch.cat([parameter.detach().reshape(-1) for parameter in parameters])


def _flat_gradients(value, parameters):
    gradients = torch.autograd.grad(value, parameters, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(parameter) if gradient is None else gradient.detach()).reshape(-1)
                      for parameter, gradient in zip(parameters, gradients, strict=True)])


@torch.no_grad()
def _copy_flat(parameters, values):
    offset = 0
    for parameter in parameters:
        width = parameter.numel()
        parameter.copy_(values[offset:offset + width].reshape_as(parameter))
        offset += width
    if offset != values.numel():
        raise ValueError("Flat actor state has the wrong length")


class LexicographicSACAgent(ReplayAgentBase):
    algorithm = "sac_lexicographic"
    config_type = SACConfig

    def __init__(self, observation_dim, config, device="cpu", seed=0, *, multiobjective=None):
        self._initialize_common(config, device, seed)
        self.multiobjective = (MultiobjectiveConfig() if multiobjective is None else
            multiobjective if isinstance(multiobjective, MultiobjectiveConfig) else
            MultiobjectiveConfig.from_dict(multiobjective)).validate()
        self.spec = actor_spec(observation_dim, resolved_hidden_sizes(self.settings, "actor"),
            scale_mode=self.settings["actor_scale_mode"],
            log_std_min=self.settings["log_std_min"], log_std_max=self.settings["log_std_max"])
        self.actor = actor_from_spec(self.spec, self.device)
        self.critic = MultiObjectiveTwinCritics(observation_dim, self.spec["action_dim"],
                                               resolved_hidden_sizes(self.settings, "critic")).to(self.device)
        self.critic_target = deepcopy(self.critic).requires_grad_(False)
        self.actor_parameters = list(self.actor.parameters())
        self.critic_parameters = list(self.critic.parameters())
        rate = self.settings["learning_rate"]
        self.actor_optimizer = torch.optim.Adam(self.actor_parameters,
                                                lr=self.settings["actor_learning_rate"] or rate)
        self.critic_optimizer = torch.optim.Adam(self.critic_parameters,
                                                 lr=self.settings["critic_learning_rate"] or rate)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(float(self.settings["alpha_init"])),
                                                   device=self.device),
                                      requires_grad=not self.settings["fixed_alpha"])
        self.alpha_optimizer = None if self.settings["fixed_alpha"] else torch.optim.Adam(
            [self.log_alpha], lr=self.settings["alpha_learning_rate"] or rate)
        self._bound_alpha()
        self.phase = "feasibility"
        self.protected_cost_limits = {}
        self.multipliers = torch.zeros(len(COST_NAMES), device=self.device)
        self.multipliers[:2] = self.multiobjective.dual_initial
        self._mapped_dual_updates = 0
        self._training_dual_updates = torch.zeros((), dtype=torch.int64, device=self.device)
        self._last_training_dual_costs = torch.zeros(len(COST_NAMES), device=self.device)
        self.last_dual_costs = None
        self.last_dual_source = None

    @property
    def alpha(self):
        return self.log_alpha.detach().exp()

    @property
    def target_entropy(self):
        target = self.settings["target_entropy"]
        return -float(self.spec["action_dim"]) if target == "auto" else float(target)

    @torch.no_grad()
    def _bound_alpha(self):
        lower, upper = self.settings["min_alpha"], self.settings["max_alpha"]
        if lower is not None or upper is not None:
            self.log_alpha.clamp_(min=None if lower is None else math.log(float(lower)),
                                  max=None if upper is None else math.log(float(upper)))

    def _sample(self, observation):
        values = TensorDict({"observation": observation}, batch_size=observation.shape[:-1],
                            device=observation.device)
        distribution = self.actor.get_dist(values)
        # Sample in pre-tanh space and use the stable tanh log-determinant.
        # TanhNormal.log_prob(rsample()) must invert tanh; once the pre-tanh mean
        # exceeds ~7 float32 rounds the action to exactly +/-1 and the recovered
        # log-probability explodes (fake entropy of 1e2..1e7), which the entropy
        # bonus then rewards, diverging the reward critic.
        base = torch.distributions.Normal(distribution.loc, distribution.scale)
        pre_tanh = base.rsample()
        action = torch.tanh(pre_tanh)
        log_det = 2.0 * (math.log(2.0) - pre_tanh - nn.functional.softplus(-2.0 * pre_tanh))
        log_probability = (base.log_prob(pre_tanh) - log_det).reshape(observation.shape[0], -1).sum(-1, keepdim=True)
        return action, log_probability

    @torch.no_grad()
    def collect_action(self, observation):
        return actor_action(self.actor, observation), {}

    def _validate_phase(self, phase, protected_cost_limits):
        if phase not in ("feasibility", *self.multiobjective.objective_order):
            raise ValueError("Unknown lexicographic objective phase")
        if not isinstance(protected_cost_limits, Mapping):
            raise ValueError("Protected costs must be a mapping")
        previous = (() if phase == "feasibility" else
                    self.multiobjective.objective_order[:self.multiobjective.objective_order.index(phase)])
        if set(protected_cost_limits) != set(previous):
            raise ValueError("Every earlier objective, and only an earlier objective, must have a frozen limit")
        for name, value in protected_cost_limits.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid protected cost limit for {name}")
        return dict(protected_cost_limits)

    def set_objective_phase(self, phase="feasibility", protected_cost_limits=None):
        """Set the phase chosen by independently validated evaluation evidence.

        The controller owns admission and frozen baseline selection; this
        method does not fabricate qualification from an optimizer loss. It
        leaves the actor, critics, replay and optimizer states intact.
        """
        limits = self._validate_phase(phase, {} if protected_cost_limits is None else protected_cost_limits)
        self.phase, self.protected_cost_limits = phase, limits
        # Multipliers for an unprotected objective cannot affect another
        # phase, nor be inherited if a new curriculum/reward resets priorities.
        with torch.no_grad():
            for index, name in enumerate(COST_NAMES[2:], start=2):
                if name not in limits:
                    self.multipliers[index] = 0.0
        return self.multiobjective_status()

    def _constraints(self):
        limits = {"angle": self.multiobjective.angle_violation_budget,
                  "position": self.multiobjective.position_violation_budget,
                  **self.protected_cost_limits}
        return [(COST_NAMES.index(name), float(value)) for name, value in limits.items()]

    @property
    def dual_updates(self):
        """Host counter for infrequent status/checkpoint boundaries only."""
        return self._mapped_dual_updates + int(self._training_dual_updates.detach().cpu())

    def _dual_observations(self):
        training_updates = int(self._training_dual_updates.detach().cpu())
        if training_updates:
            costs = dict(zip(COST_NAMES, self._last_training_dual_costs.detach().cpu().tolist(), strict=True))
            source = "training_episodes"
        else:
            costs, source = self.last_dual_costs, self.last_dual_source
        return self._mapped_dual_updates + training_updates, costs, source

    @torch.no_grad()
    def update_multipliers_tensor(self, cost_sums, episode_count):
        """Device-resident dual update from completed stochastic episodes.

        The runner sums episode totals per collection block. A block with no
        completed episodes is an exact no-op for multipliers and diagnostics.
        No scalar is copied to the host on this path. Cost labels are validated
        when transitions enter replay; the producer must supply finite sums
        and a finite nonnegative scalar count.
        """
        if (not torch.is_tensor(cost_sums) or cost_sums.shape != (len(COST_NAMES),) or
                not torch.is_tensor(episode_count) or episode_count.numel() != 1):
            raise ValueError("Expected five episode-cost sums and one episode count")
        sums = cost_sums.detach().to(device=self.device, dtype=self.multipliers.dtype)
        count = episode_count.detach().to(device=self.device, dtype=self.multipliers.dtype).reshape(())
        # _assert_async enqueues validation on CUDA without a scalar host copy.
        # It also gives immediate, informative failures for invalid CPU input.
        torch._assert_async(torch.isfinite(sums).all() & (sums >= 0).all() &
                            torch.isfinite(count) & (count >= 0) & (count == count.floor()),
                            "Episode costs/count must be finite, nonnegative, with integral count")
        has_episodes = count > 0
        means = sums / count.clamp_min(1.0)
        updated = self.multipliers.clone()
        for index, limit in self._constraints():
            updated[index] += self.multiobjective.dual_learning_rate * (means[index] - limit)
        updated.clamp_(0.0, self.multiobjective.dual_max)
        self.multipliers.copy_(torch.where(has_episodes, updated, self.multipliers))
        self._last_training_dual_costs.copy_(torch.where(has_episodes, means, self._last_training_dual_costs))
        self._training_dual_updates.add_(has_episodes.to(torch.int64))
        return {"multipliers": self.multipliers.detach().clone(),
                "dual_updates": self._training_dual_updates + self._mapped_dual_updates,
                "completed_episodes": count}

    @torch.no_grad()
    def update_multipliers(self, costs, *, source="episodes"):
        """Projected dual ascent from complete episode means, not replay Q.

        The caller supplies observed mean *episode* costs for the constrained
        signals, and records whether they came from stochastic training or
        deterministic held-out evaluations. The latter is a deployment-policy
        adaptation heuristic and is not a stochastic CMDP guarantee.
        """
        if not isinstance(costs, Mapping):
            raise ValueError("Dual updates require named complete-episode mean costs")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("A dual observation source is required")
        unknown = set(costs) - set(COST_NAMES)
        if unknown:
            raise ValueError(f"Unknown mean cost names: {sorted(unknown)}")
        constraints = self._constraints()
        required = {COST_NAMES[index] for index, _ in constraints}
        if not required.issubset(costs):
            raise ValueError(f"Missing observed constrained costs: {sorted(required - set(costs))}")
        for name, value in costs.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid observed mean episode cost: {name}")
        updated = self.multipliers.clone()
        for index, limit in constraints:
            updated[index] += self.multiobjective.dual_learning_rate * (float(costs[COST_NAMES[index]]) - limit)
        updated.clamp_(0.0, self.multiobjective.dual_max)
        self.multipliers.copy_(updated)
        self._mapped_dual_updates = self.dual_updates + 1
        self._training_dual_updates.zero_()
        self.last_dual_costs = dict(costs)
        self.last_dual_source = source
        return self.multiobjective_status()

    def multiobjective_status(self):
        updates, costs, source = self._dual_observations()
        return {
            "phase": self.phase, "objective_order": list(self.multiobjective.objective_order),
            "protected_cost_limits": dict(self.protected_cost_limits),
            "multipliers": dict(zip(COST_NAMES, self.multipliers.detach().cpu().tolist(), strict=True)),
            "dual_updates": updates, "last_dual_costs": costs,
            "last_dual_source": source, "spec_hash": self.multiobjective.digest,
            "gradient_projection": self.multiobjective.project_constraints,
        }

    def _labels(self, batch):
        if ("next", "multiobjective_costs") not in batch.keys(True):
            raise ValueError("Lexicographic SAC requires recorded next.multiobjective_costs")
        costs = batch["next", "multiobjective_costs"].float()
        if costs.shape != (batch.numel(), len(COST_NAMES)):
            raise ValueError("Lexicographic SAC requires five cost labels per transition")
        if not torch.isfinite(costs).all() or (costs < 0).any():
            raise ValueError("Multiobjective cost labels must be finite and nonnegative")
        return costs

    def extend(self, transitions):
        flat = transitions.detach().reshape(-1)
        self._labels(flat)
        super().extend(flat)

    @torch.no_grad()
    def target_values(self, batch, alpha=None):
        alpha = self.alpha if alpha is None else alpha
        observation = batch["next", "observation"].float()
        action, log_probability = self._sample(observation)
        prediction = self.critic_target(observation, action)
        # The horizon is part of this task's state. A truncated episode is a
        # genuine finite-horizon end, not an artificial rollout chunk cutoff.
        done = batch["next", "terminated"].bool() | batch["next", "truncated"].bool()
        return finite_horizon_targets(batch["next", "reward"].float(), self._labels(batch), done,
            prediction, log_probability, alpha, self.settings["gamma"], self.multiobjective.cost_gamma)

    def update(self, batch=None):
        batch = self._batch(batch)
        observation, action = batch["observation"].float(), batch["action"].float()
        alpha = self.alpha.clone()
        targets = self.target_values(batch, alpha)
        predictions = self.critic(observation, action)
        head_losses = (predictions - targets[:, None, :]).square().mean(dim=(0, 1))
        critic_loss = head_losses.mean()
        if not torch.isfinite(critic_loss):
            raise RuntimeError("Non-finite multiobjective critic loss")
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        if self.alpha_optimizer is not None:
            self.alpha_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_norm = self._gradient_norm(self.critic_parameters)
        if not torch.isfinite(critic_norm):
            raise RuntimeError("Non-finite multiobjective critic gradient")
        self.critic_optimizer.step()
        next_update = self.gradient_updates + 1
        actor_due = next_update % self.settings["policy_update_interval"] == 0
        alpha_due = actor_due and self.alpha_optimizer is not None
        target_due = next_update % self.settings["target_update_interval"] == 0
        actor_norm = alpha_norm = torch.zeros((), device=self.device)
        projection = {name: torch.zeros((), device=self.device) for name in
                      ("projection_distance", "projection_max_violation", "projection_fallback", "projection_constraints")}
        constraints = self._constraints()
        with frozen_parameters(self.critic), torch.set_grad_enabled(actor_due):
            policy_action, log_probability = self._sample(observation)
            reward_q, cost_q = pessimistic_values(self.critic(observation, policy_action))
            means = cost_q.mean(dim=0)
            if self.phase == "feasibility":
                primary_loss = -reward_q.mean()
            else:
                primary_loss = means[COST_NAMES.index(self.phase)]
            constraint_loss = sum((self.multipliers[index].detach() * (means[index] - limit)
                                   for index, limit in constraints), start=means.new_zeros(()))
            actor_entropy_loss = (alpha * log_probability).mean()
            actor_loss = primary_loss + constraint_loss + actor_entropy_loss
            anchor = self._actor_regularization() if actor_due else None
            if anchor is not None:
                actor_loss = actor_loss + anchor
            if not torch.isfinite(actor_loss):
                raise RuntimeError("Non-finite multiobjective actor loss")
            if actor_due:
                protected_gradients = []
                if self.multiobjective.project_constraints and self.phase != "feasibility":
                    for index, limit in constraints:
                        gradient = _flat_gradients(means[index], self.actor_parameters)
                        # Hard limits are always protected during refinement;
                        # an earlier soft priority may use its explicit epsilon.
                        active = (means.new_tensor(True, dtype=torch.bool) if index < 2 else
                                  means[index].detach() >= limit - self.multiobjective.projection_tolerance)
                        protected_gradients.append(gradient * active.to(gradient.dtype))
                actor_loss.backward()
                actor_norm = self._gradient_norm(self.actor_parameters)
                if not torch.isfinite(actor_norm):
                    raise RuntimeError("Non-finite multiobjective actor gradient")
                before = _flat_values(self.actor_parameters) if protected_gradients else None
                self.actor_optimizer.step()
                if protected_gradients:
                    proposal = _flat_values(self.actor_parameters) - before
                    step, projection = project_halfspaces(proposal, torch.stack(protected_gradients),
                        iterations=self.multiobjective.projection_iterations,
                        tolerance=self.multiobjective.projection_tolerance)
                    _copy_flat(self.actor_parameters, before + step)
                self.actor_updates += 1
        alpha_loss = -(self.log_alpha * (log_probability.detach() + self.target_entropy)).mean()
        if alpha_due:
            alpha_loss.backward()
            alpha_norm = self._gradient_norm([self.log_alpha])
            if not torch.isfinite(alpha_norm):
                raise RuntimeError("Non-finite multiobjective entropy gradient")
            self.alpha_optimizer.step()
            self.alpha_updates += 1
            self._bound_alpha()
        if target_due:
            polyak_update(self.critic, self.critic_target, self.settings["tau"])
            self.target_updates += 1
        self.gradient_updates = next_update
        metrics = {
            "loss_actor": actor_loss.detach(), "loss_qvalue": critic_loss.detach(),
            "actor_q_loss": primary_loss.detach(), "actor_primary_loss": primary_loss.detach(),
            "actor_constraint_loss": constraint_loss.detach(), "actor_entropy_loss": actor_entropy_loss.detach(),
            "loss_alpha": alpha_loss.detach(), "actor_alpha": alpha, "alpha": self.alpha,
            "entropy": -log_probability.detach().mean(), "actor_grad_norm": actor_norm,
            "critic_grad_norm": critic_norm, "alpha_grad_norm": alpha_norm,
            "q_mean": predictions[:, :, 0].mean().detach(),
            "q_std": predictions[:, :, 0].std(unbiased=False).detach(),
            "alpha_updated": torch.full((), float(alpha_due), device=self.device),
            "alpha_updates": torch.full((), float(self.alpha_updates), device=self.device),
            "lr_alpha": torch.full((), self.learning_rates()["alpha"] or 0.0, device=self.device),
            "dual_updates": self._training_dual_updates.to(torch.float32) + self._mapped_dual_updates,
            **self._counter_metrics(actor_due, target_due, alpha_due), **projection,
        }
        for index, name in enumerate(("reward", *COST_NAMES)):
            metrics[f"loss_{name}_critic"] = head_losses[index].detach()
        for index, name in enumerate(COST_NAMES):
            metrics[f"cost_q_{name}"] = means[index].detach()
            metrics[f"lambda_{name}"] = self.multipliers[index].detach().clone()
        return metrics

    def state_dict(self, include_replay=False):
        updates, costs, source = self._dual_observations()
        return {
            **self._common_state(include_replay),
            "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(), "log_alpha": self.log_alpha.detach().clone(),
            "multiobjective": self.multiobjective.to_dict(), "phase": self.phase,
            "protected_cost_limits": dict(self.protected_cost_limits),
            "multipliers": self.multipliers.detach().clone(), "dual_updates": updates,
            "last_dual_costs": deepcopy(costs), "last_dual_source": source,
        }

    def load_state_dict(self, state, restore_replay=True):
        self._validate_state(state)
        if MultiobjectiveConfig.from_dict(state.get("multiobjective")).to_dict() != self.multiobjective.to_dict():
            raise ValueError("Checkpoint multiobjective task differs from this run")
        limits = self._validate_phase(state.get("phase"), state.get("protected_cost_limits"))
        multipliers = state.get("multipliers")
        if (not torch.is_tensor(multipliers) or multipliers.shape != (len(COST_NAMES),) or
                not torch.isfinite(multipliers).all() or (multipliers < 0).any() or
                (multipliers > self.multiobjective.dual_max).any()):
            raise ValueError("Checkpoint constraint multipliers are invalid")
        dual_updates = state.get("dual_updates")
        if isinstance(dual_updates, bool) or not isinstance(dual_updates, int) or dual_updates < 0:
            raise ValueError("Checkpoint dual update counter is invalid")
        dual_costs, dual_source = state.get("last_dual_costs"), state.get("last_dual_source")
        if dual_updates:
            if (not isinstance(dual_costs, Mapping) or not {"angle", "position"}.issubset(dual_costs) or
                    set(dual_costs) - set(COST_NAMES) or
                    not isinstance(dual_source, str) or not dual_source.strip()):
                raise ValueError("Checkpoint dual observation metadata is invalid")
            for value in dual_costs.values():
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError("Checkpoint observed episode costs are invalid")
        elif dual_costs is not None or dual_source is not None:
            raise ValueError("Checkpoint has dual observations without an update")
        log_alpha = state.get("log_alpha")
        if not torch.is_tensor(log_alpha) or log_alpha.numel() != 1 or not torch.isfinite(log_alpha).all():
            raise ValueError("Checkpoint entropy temperature is invalid")
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.critic_target.load_state_dict(state["critic_target"])
        with torch.no_grad():
            self.log_alpha.copy_(log_alpha.reshape(()))
            self.multipliers.copy_(multipliers.to(self.device))
        self._bound_alpha()
        self.phase, self.protected_cost_limits = state["phase"], limits
        self._mapped_dual_updates = dual_updates
        self._training_dual_updates.zero_()
        self._last_training_dual_costs.zero_()
        self.last_dual_costs, self.last_dual_source = deepcopy(dual_costs), dual_source
        return self._restore_common(state, restore_replay)


__all__ = ["LexicographicSACAgent", "MultiObjectiveTwinCritics", "pessimistic_values",
           "finite_horizon_targets", "project_halfspaces"]
