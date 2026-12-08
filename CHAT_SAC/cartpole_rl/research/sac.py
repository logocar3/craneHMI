"""TorchRL SAC components shared by the learner and independent evaluators.

The algorithm, twin critic functionalization, entropy objective, target updates
and replay storage come from TorchRL. This module supplies the small networks
and their configuration, while keeping the policy's inputs limited to the
measurement/action history provided by the environment.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from collections import OrderedDict
import math
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from tensordict import TensorDict, TensorDictBase
from tensordict.nn import (
    InteractionType, NormalParamExtractor, TensorDictModule, set_interaction_type,
)
from torchrl.data import Bounded, LazyTensorStorage, TensorDictReplayBuffer
from torchrl.modules import ProbabilisticActor, TanhNormal
from torchrl.objectives import SACLoss, SoftUpdate

from .network_architectures import resolved_hidden_sizes
from torchrl.objectives.utils import ValueEstimators

from .config import SACConfig
from .runtime_control import SAC_RUNTIME_FIELDS


def _mapping(config: Any) -> dict[str, Any]:
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError("SAC configuration must be a dataclass or mapping")


def _normalized_settings(config: Any) -> dict[str, Any]:
    """Hydrate old settings with defaults that retain the original algorithm.

    New-run presets enable enhancements explicitly. Missing keys in a schema-1
    checkpoint therefore still mean a softplus actor, shared constant rate,
    unbounded temperature, and one actor/target update per critic update.
    """
    settings = SACConfig(**_mapping(config))
    settings.validate()
    return asdict(settings)


def _pack_replay(value: Any) -> Any:
    """Represent TensorDict replay containers using weights-only-safe values."""
    if isinstance(value, TensorDictBase):
        return {"__tensordict__": True, "batch_size": list(value.batch_size),
                "data": {key: _pack_replay(item) for key, item in value.items()}}
    if isinstance(value, OrderedDict):
        # TensorDict.state_dict stores batch dimensions, nested-key structure
        # and devices on OrderedDict._metadata, not ordinary mapping keys.
        # Preserve that metadata explicitly across generic checkpoint cloning.
        return {"__ordered_state_dict__": True,
                "data": {key: _pack_replay(item) for key, item in value.items()},
                "metadata": _pack_replay(getattr(value, "_metadata", {}))}
    if isinstance(value, Mapping):
        return {key: _pack_replay(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_pack_replay(item) for item in value)
    if isinstance(value, list):
        return [_pack_replay(item) for item in value]
    return value


def _unpack_replay(value: Any, device: torch.device) -> Any:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, torch.device):
        return device
    if isinstance(value, Mapping):
        if value.get("__ordered_state_dict__") is True:
            result = OrderedDict((key, _unpack_replay(item, device)) for key, item in value["data"].items())
            result._metadata = _unpack_replay(value["metadata"], device)
            return result
        if value.get("__tensordict__") is True:
            return TensorDict({key: _unpack_replay(item, device) for key, item in value["data"].items()},
                              batch_size=value["batch_size"], device=device)
        return {key: _unpack_replay(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_unpack_replay(item, device) for item in value)
    if isinstance(value, list):
        return [_unpack_replay(item, device) for item in value]
    return value


def _mlp(input_dim: int, output_dim: int, hidden_sizes: Sequence[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = int(input_dim)
    for size in hidden_sizes:
        layers.extend((nn.Linear(width, int(size)), nn.ReLU()))
        width = int(size)
    layers.append(nn.Linear(width, int(output_dim)))
    return nn.Sequential(*layers)


class _BoundedNormalParams(nn.Module):
    """Smoothly map a learned log standard deviation into finite bounds.

    This parameter head follows CleanRL's tanh mapping. TorchRL's TanhNormal
    still owns sampling and the transformed-density correction.
    """

    def __init__(self, minimum: float, maximum: float):
        super().__init__()
        if not math.isfinite(minimum) or not math.isfinite(maximum) or not minimum < maximum:
            raise ValueError("log_std_min and log_std_max must be finite and ordered")
        if minimum < -40 or maximum > 40:
            raise ValueError("Log-standard-deviation bounds must be within [-40, 40]")
        self.minimum, self.maximum = float(minimum), float(maximum)

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        location, raw_log_std = values.chunk(2, dim=-1)
        log_std = self.minimum + 0.5 * (self.maximum - self.minimum) * (raw_log_std.tanh() + 1)
        return location, log_std.exp()


def actor_spec(observation_dim: int, hidden_sizes: Sequence[int] = (128, 128),
               action_dim: int = 1, *, scale_mode: str = "softplus",
               log_std_min: float = -5.0, log_std_max: float = 2.0) -> dict[str, Any]:
    """Portable actor construction metadata; contains no simulator state."""
    if scale_mode not in ("softplus", "bounded_log_std"):
        raise ValueError("Unsupported actor scale mode")
    result = {
        "architecture": "torchrl_tanh_normal_mlp_v1",
        "observation_dim": int(observation_dim),
        "action_dim": int(action_dim),
        "hidden_sizes": [int(size) for size in hidden_sizes],
    }
    if scale_mode == "bounded_log_std":
        # Keep the v1 dictionary exactly unchanged so existing policy weights
        # retain their original interpretation and snapshot identity.
        result.update(architecture="torchrl_tanh_normal_mlp_v2", scale_mode=scale_mode,
                      log_std_min=float(log_std_min), log_std_max=float(log_std_max))
    return result


def build_actor(observation_dim: int, action_dim: int = 1,
                hidden_sizes: Sequence[int] = (128, 128),
                device: str | torch.device = "cpu", *, scale_mode: str = "softplus",
                log_std_min: float = -5.0, log_std_max: float = 2.0) -> ProbabilisticActor:
    """Construct an actor whose action is normalized command voltage [-1, 1]."""
    if observation_dim < 1 or action_dim < 1 or not hidden_sizes or any(size < 1 for size in hidden_sizes):
        raise ValueError("Actor dimensions and hidden sizes must be positive")
    if scale_mode == "softplus":
        extractor = NormalParamExtractor()
    elif scale_mode == "bounded_log_std":
        extractor = _BoundedNormalParams(log_std_min, log_std_max)
    else:
        raise ValueError("Unsupported actor scale mode")
    network = nn.Sequential(_mlp(observation_dim, 2 * action_dim, hidden_sizes), extractor).to(device)
    module = TensorDictModule(network, in_keys=["observation"], out_keys=["loc", "scale"])
    return ProbabilisticActor(
        module=module,
        in_keys=["loc", "scale"],
        out_keys=["action"],
        spec=Bounded(-1.0, 1.0, shape=(action_dim,), device=device),
        distribution_class=TanhNormal,
        distribution_kwargs={"low": -1.0, "high": 1.0, "tanh_loc": False},
        default_interaction_type=InteractionType.RANDOM,
        return_log_prob=False,
    ).to(device)


def actor_from_spec(spec: Mapping[str, Any], device: str | torch.device = "cpu") -> ProbabilisticActor:
    architecture = spec.get("architecture", "torchrl_tanh_normal_mlp_v1")
    options = {}
    if architecture == "torchrl_tanh_normal_mlp_v2":
        if spec.get("scale_mode") != "bounded_log_std":
            raise ValueError("Unsupported v2 actor scale mode")
        options = {"scale_mode": "bounded_log_std", "log_std_min": float(spec["log_std_min"]),
                   "log_std_max": float(spec["log_std_max"])}
    elif architecture != "torchrl_tanh_normal_mlp_v1":
        raise ValueError("Unsupported actor architecture")
    return build_actor(int(spec["observation_dim"]), int(spec.get("action_dim", 1)),
                       tuple(spec["hidden_sizes"]), device, **options)


def actor_action(actor: ProbabilisticActor, observation: torch.Tensor,
                 deterministic: bool = False) -> torch.Tensor:
    """Sample the actor, or use its TanhNormal deterministic action for testing.

    The deterministic convention is TorchRL's ``DETERMINISTIC`` interaction,
    which uses the transformed location for TanhNormal. It is not a Monte Carlo
    estimate of the squashed distribution mean.
    """
    td = TensorDict({"observation": observation}, batch_size=observation.shape[:-1],
                    device=observation.device)
    interaction = InteractionType.DETERMINISTIC if deterministic else InteractionType.RANDOM
    with set_interaction_type(interaction):
        return actor(td)["action"]


class _QNetwork(nn.Module):
    def __init__(self, observation_dim: int, action_dim: int, hidden_sizes: Sequence[int]):
        super().__init__()
        self.network = _mlp(observation_dim + action_dim, 1, hidden_sizes)

    def forward(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat((observation, action), dim=-1))


def _actor_objective_metrics(losses: TensorDictBase) -> dict[str, torch.Tensor]:
    """Split the same uniform-replay actor objective without sampling again.

    TorchRL returns the mean actor loss, the sampled entropy ``-mean(log pi)``
    and the temperature used for that forward. Therefore the explicit entropy
    term is ``-alpha * entropy`` and the remaining term is ``-mean(min Q)``.
    This is a soft Q estimate, not a measured sum of environment rewards: its
    Bellman target already contains future entropy. Actual episode return is
    logged separately by the runner. The actor temperature must be retained
    here because the optimizer can change it before telemetry is published.

    The learner uses ordinary uniform replay and the mean SAC loss reduction.
    These detached diagnostics change neither the objective nor RNG state.
    """
    alpha = losses["alpha"].detach()
    entropy_term = -alpha * losses["entropy"].detach()
    return {"actor_alpha": alpha,
            "actor_entropy_loss": entropy_term,
            "actor_q_loss": losses["loss_actor"].detach() - entropy_term}


class SACAgent:
    """A configured TorchRL SAC loss, optimizers, and ordinary tensor replay.

    ``update`` returns detached device scalars. Only the runner's throttled
    logging path moves those values to the CPU. Actor snapshots contain only
    ``actor.state_dict()`` and ``spec``; complete checkpoints also retain the
    loss module (including target networks), optimizers, and optional replay.
    """

    def __init__(self, observation_dim: int, config: Any,
                 device: str | torch.device = "cpu", seed: int = 0, *, cuda_graphs: bool = False):
        self.settings = _normalized_settings(config)
        self.device = torch.device(device)
        torch.manual_seed(int(seed))
        storage_device = self.settings.get("replay_device", "same")
        self.replay_device = self.device if storage_device == "same" else torch.device(storage_device)
        self.spec = actor_spec(observation_dim, resolved_hidden_sizes(self.settings, "actor"),
                               scale_mode=self.settings["actor_scale_mode"],
                               log_std_min=self.settings["log_std_min"],
                               log_std_max=self.settings["log_std_max"])
        self.actor = actor_from_spec(self.spec, self.device)
        self.qvalue = TensorDictModule(
            _QNetwork(observation_dim, 1, resolved_hidden_sizes(self.settings, "critic")).to(self.device),
            in_keys=["observation", "action"], out_keys=["state_action_value"],
        )
        self.loss = SACLoss(
            actor_network=self.actor,
            qvalue_network=self.qvalue,
            num_qvalue_nets=2,
            loss_function="smooth_l1",
            alpha_init=float(self.settings.get("alpha_init", 0.2)),
            min_alpha=self.settings["min_alpha"],
            max_alpha=self.settings["max_alpha"],
            fixed_alpha=bool(self.settings.get("fixed_alpha", False)),
            target_entropy=self.settings.get("target_entropy", "auto"),
            delay_qvalue=True,
        ).to(self.device)
        self.loss.make_value_estimator(ValueEstimators.TD0,
                                      gamma=float(self.settings.get("gamma", 0.9994988714245354)))
        self.target_updater = SoftUpdate(self.loss, tau=float(self.settings.get("tau", 0.005)))
        learning_rate = float(self.settings.get("learning_rate", 3e-4))
        self.actor_parameters = list(self.loss.actor_network_params.parameters())
        self.critic_parameters = list(self.loss.qvalue_network_params.parameters())
        actor_rate = self.settings["actor_learning_rate"] or learning_rate
        critic_rate = self.settings["critic_learning_rate"] or learning_rate
        alpha_rate = self.settings["alpha_learning_rate"] or learning_rate
        self.actor_optimizer = torch.optim.Adam(self.actor_parameters, lr=actor_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic_parameters, lr=critic_rate)
        self.alpha_optimizer = None if self.settings.get("fixed_alpha", False) else torch.optim.Adam(
            [self.loss.log_alpha], lr=alpha_rate)
        self.gradient_updates = 0
        self.actor_updates = self.alpha_updates = self.target_updates = 0
        self.policy_update_interval = self.settings["policy_update_interval"]
        self.target_update_interval = self.settings["target_update_interval"]
        # A live interval change starts a new counter segment. A fixed interval
        # retains the exact schema-2 counters/checkpoints used by older runs.
        self._update_schedule = None
        self._reward_function = None
        self._reward_simulator = None
        self._reward_history_length = None
        self.seed = int(seed)
        # Optional extra actor loss (policy-protection anchoring); None leaves updates unchanged.
        self.actor_regularizer = None
        self.replay = self._new_replay()
        # Optional CUDA-graph replay of the update (CUDA learner only). It
        # changes how the update executes, not what it computes, and is not
        # part of the SAC settings or checkpoint identity.
        self._graph = None
        if cuda_graphs and self.device.type == "cuda":
            from .cuda_graph_update import CudaGraphUpdater
            self._graph = CudaGraphUpdater(self)

    def _invalidate_graphs(self) -> None:
        if self._graph is not None:
            self._graph.invalidate()

    # ``update(protected=..., protected_fraction=...)`` mixes reservoir rows itself.
    accepts_protected_replay = True

    @property
    def cuda_graph_status(self) -> dict[str, Any] | None:
        return None if self._graph is None else self._graph.status()

    def learning_rates(self) -> dict[str, float | None]:
        """Current optimizer rates, including adjustments made by the runner."""
        return {"actor": self.actor_optimizer.param_groups[0]["lr"],
                "critic": self.critic_optimizer.param_groups[0]["lr"],
                "alpha": None if self.alpha_optimizer is None else self.alpha_optimizer.param_groups[0]["lr"]}

    def runtime_settings(self) -> dict[str, Any]:
        """Editable values, with rates read from the actual optimizers."""
        values = {name: self.settings[name] for name in sorted(SAC_RUNTIME_FIELDS)}
        values.update({name + "_learning_rate": rate for name, rate in self.learning_rates().items()})
        return values

    def validate_runtime_settings(self, changes: Mapping[str, Any]) -> dict[str, Any]:
        """Return prospective settings without touching parameters or Adam state."""
        if not isinstance(changes, Mapping):
            raise ValueError("Online optimization settings must be a mapping")
        unknown = set(changes) - SAC_RUNTIME_FIELDS
        if unknown:
            raise ValueError(f"These SAC settings cannot be changed online: {sorted(unknown)}")
        if (self.alpha_optimizer is None and "alpha_learning_rate" in changes
                and changes["alpha_learning_rate"] is not None):
            raise ValueError("This run uses fixed alpha and has no entropy optimizer")
        # Explicit rates must be numbers. None is meaningful only for the
        # absent fixed-alpha optimizer, not a request to reset another rate.
        for name in ("actor_learning_rate", "critic_learning_rate", "alpha_learning_rate"):
            if name in changes and changes[name] is None and not (
                    name == "alpha_learning_rate" and self.alpha_optimizer is None):
                raise ValueError(f"{name} must be a positive number for an online update")
        # All SAC numerical buffers and the policy are float32. Reject inputs
        # that are JSON-finite but would overflow when copied to these buffers.
        # Do this before float conversion inside ordinary config validation:
        # a JSON integer can also be larger than a Python float can represent.
        float32_max = torch.finfo(torch.float32).max
        for name, value in changes.items():
            if (isinstance(value, (int, float)) and not isinstance(value, bool)
                    and abs(value) > float32_max):
                raise ValueError(f"{name} is outside the representable float32 range")
        candidate = SACConfig(**{**self.settings, **dict(changes)})
        candidate.validate()
        return asdict(candidate)

    def apply_runtime_settings(self, changes: Mapping[str, Any]) -> dict[str, Any]:
        """Apply one prevalidated change at a rollout boundary, preserving Adam.

        Every field is validated before mutation. The runner performs the
        corresponding reward/config validation before calling this method for
        a combined request. Replacing SoftUpdate here would reinitialize its
        targets; changing its decay instead preserves the learned target nets.
        """
        candidate = self.validate_runtime_settings(changes)
        if (candidate["policy_update_interval"] != self.policy_update_interval or
                candidate["target_update_interval"] != self.target_update_interval):
            self._update_schedule = {
                "start_update": self.gradient_updates, "actor_updates": self.actor_updates,
                "alpha_updates": self.alpha_updates, "target_updates": self.target_updates,
            }
        with torch.no_grad():
            if "gamma" in changes:
                self.loss.value_estimator.gamma.fill_(float(candidate["gamma"]))
            if "target_entropy" in changes:
                target = candidate["target_entropy"]
                value = -float(self.spec["action_dim"]) if target == "auto" else float(target)
                self.loss.target_entropy.fill_(value)
        if "tau" in changes:
            self.target_updater.eps = 1.0 - float(candidate["tau"])
        for name, optimizer in (("actor", self.actor_optimizer), ("critic", self.critic_optimizer),
                                ("alpha", self.alpha_optimizer)):
            field = name + "_learning_rate"
            if field in changes and optimizer is not None:
                for group in optimizer.param_groups:
                    group["lr"] = float(candidate[field])
        self.settings = candidate
        self.policy_update_interval = candidate["policy_update_interval"]
        self.target_update_interval = candidate["target_update_interval"]
        # Recorded graphs hold tau, the clip norm and the batch shape as constants.
        self._invalidate_graphs()
        # TorchRL 0.15 exposes batch_size as a read-only property; sample's
        # public override is used below, so the storage and writer stay intact.
        return self.runtime_settings()

    def set_reward_config(self, reward, simulator, history_length: int = 16, *, history_steps: int = 16) -> None:
        """Relabel every sampled minibatch with this reward, including old data.

        The compiled function lives only in memory; the runner's effective
        configuration/checkpoint owns its reproducible expression and revision.
        """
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

    def _gradient_norm(self, parameters, maximum=None) -> torch.Tensor:
        """Return the norm before optional clipping without a host scalar read."""
        if maximum is not None:
            return nn.utils.clip_grad_norm_(parameters, float(maximum)).detach()
        norms = [parameter.grad.detach().norm(2) for parameter in parameters if parameter.grad is not None]
        if not norms:
            return torch.zeros((), device=self.device)
        return torch.stack(norms).norm(2)

    def _bound_alpha(self) -> None:
        # SACLoss applies its configured bounds when reading _alpha. Also
        # enforce them after Adam so saved optimizer/model state never exposes
        # an out-of-range temperature between updates.
        if self.settings["min_alpha"] is not None or self.settings["max_alpha"] is not None:
            with torch.no_grad():
                self.loss.log_alpha.clamp_(min=self.loss.min_log_alpha, max=self.loss.max_log_alpha)

    def _new_replay(self) -> TensorDictReplayBuffer:
        return TensorDictReplayBuffer(
            storage=LazyTensorStorage(int(self.settings.get("replay_capacity", 300000)),
                                      device=self.replay_device),
            batch_size=int(self.settings.get("batch_size", 1024)),
            pin_memory=False,
        )

    def reset_replay(self) -> None:
        """Discard transitions from the previous dynamics without resetting SAC."""
        self.replay = self._new_replay()
        self._invalidate_graphs()

    @property
    def loss_module(self) -> SACLoss:
        return self.loss

    @property
    def replay_buffer(self) -> TensorDictReplayBuffer:
        return self.replay

    def extend(self, transitions: TensorDictBase) -> None:
        self.replay.extend(transitions.detach().reshape(-1).to(self.replay_device))

    def can_update(self) -> bool:
        return len(self.replay) >= int(self.settings.get("batch_size", 1024))

    def update(self, batch: TensorDictBase | None = None, *, protected=None,
               protected_fraction: float = 0.0) -> dict[str, torch.Tensor]:
        """Perform one critic update and scheduled actor/temperature/target steps.

        A policy interval of k performs ONE actor update per k critic updates;
        there is no burst compensation. Defaults preserve the original summed
        loss arithmetic and random-sampling order. Loss metrics are evaluated
        on every batch; *_updated flags identify which optimizers actually ran.

        ``protected`` is an optional policy-protection reservoir: that fraction
        of each sampled batch is drawn from it (see ``mixed_batch``). When CUDA
        graph updates are enabled, sampling, mixing, reward relabeling and the
        whole optimizer step replay as one recorded graph; the eager path below
        is used otherwise and computes the same objective.
        """
        if batch is None and self._graph is not None:
            metrics = self._graph.update(protected, protected_fraction)
            if metrics is not None:
                return metrics
        if batch is None and protected is not None:
            from .protection_replay import mixed_batch
            batch = mixed_batch(self, protected, protected_fraction)
        if batch is None:
            if not self.can_update():
                raise RuntimeError("Not enough replay transitions for one SAC update")
            # The public per-sample override permits live batch-size changes
            # without clearing previously collected experience.
            batch = self.replay.sample(batch_size=int(self.settings["batch_size"]))
        batch = batch.to(self.device)
        due = self._due()
        metrics = self._optimize(batch, *due, anchor=self.actor_regularizer)
        scalars = self._commit(*due)
        # These values are already host-side counters/rates. A device fill
        # avoids constructing CPU scalar tensors and synchronously copying
        # them back to CUDA in each optimizer update.
        metrics.update({key: torch.full((), float(value), device=self.device) for key, value in scalars.items()})
        return metrics

    def _due(self) -> tuple[bool, bool, bool]:
        """Which of the actor, temperature and target steps the next update performs."""
        next_update = self.gradient_updates + 1
        actor_due = next_update % self.policy_update_interval == 0
        alpha_due = actor_due and self.alpha_optimizer is not None
        target_due = next_update % self.target_update_interval == 0
        return actor_due, alpha_due, target_due

    def _optimize(self, batch: TensorDictBase, actor_due: bool, alpha_due: bool, target_due: bool,
                  anchor=None) -> dict[str, torch.Tensor]:
        """The device side of one update: relabel, losses, gradients, optimizer and target steps.

        Contains no host synchronization and no host-side bookkeeping, so it can
        be recorded into a CUDA graph (``cuda_graph_update``). Counters are
        advanced by ``_commit`` afterwards. Returns detached device metrics.
        """
        if self._reward_function is not None:
            from .rewards import relabel_batch_rewards
            batch = relabel_batch_rewards(batch, self._reward_function,
                                          self._reward_simulator, self._reward_history_length)
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        if self.alpha_optimizer is not None:
            self.alpha_optimizer.zero_grad(set_to_none=True)
        losses = self.loss(batch)
        actor_objective = _actor_objective_metrics(losses)
        objective = (losses["loss_actor"] + losses["loss_qvalue"]
                     if actor_due else losses["loss_qvalue"])
        anchor = anchor() if actor_due and anchor is not None else None
        if anchor is not None:
            objective = objective + anchor
        if alpha_due:
            objective = objective + losses["loss_alpha"]
        objective.backward()
        maximum = self.settings.get("max_grad_norm", 10.0)
        actor_norm = (self._gradient_norm(self.actor_parameters, maximum) if actor_due
                      else torch.zeros((), device=self.device))
        critic_norm = self._gradient_norm(self.critic_parameters, maximum)
        alpha_norm = (self._gradient_norm([self.loss.log_alpha]) if alpha_due
                      else torch.zeros((), device=self.device))
        if actor_due:
            self.actor_optimizer.step()
        self.critic_optimizer.step()
        if alpha_due:
            self.alpha_optimizer.step()
        self._bound_alpha()
        if target_due:
            self.target_updater.step()
        metrics = {str(key): value.detach() for key, value in losses.items()
                   if torch.is_tensor(value) and value.numel() == 1}
        metrics.update(actor_objective)
        if anchor is not None:
            metrics["actor_anchor_loss"] = anchor.detach()
        metrics.update(actor_grad_norm=actor_norm, critic_grad_norm=critic_norm, alpha_grad_norm=alpha_norm,
                       alpha=self.loss.log_alpha.detach().exp())
        with torch.no_grad(), self.loss.qvalue_network_params[0].to_module(self.qvalue):
            q = self.qvalue(batch.select("observation", "action"))["state_action_value"]
            metrics["q_mean"] = q.mean().detach()
            metrics["q_std"] = q.std(unbiased=False).detach()
        return metrics

    def _commit(self, actor_due: bool, alpha_due: bool, target_due: bool) -> dict[str, float | bool]:
        """Advance host counters after one update; return the host-known scalar metrics."""
        self.actor_updates += int(actor_due)
        self.alpha_updates += int(alpha_due)
        self.target_updates += int(target_due)
        self.gradient_updates += 1
        rates = self.learning_rates()
        return {"actor_updates": self.actor_updates, "alpha_updates": self.alpha_updates,
                "target_updates": self.target_updates, "actor_updated": actor_due,
                "alpha_updated": alpha_due, "target_updated": target_due,
                "lr_actor": rates["actor"], "lr_critic": rates["critic"], "lr_alpha": rates["alpha"] or 0.0}

    def state_dict(self, include_replay: bool = False) -> dict[str, Any]:
        result = {
            "schema_version": 3 if self._update_schedule is not None else 2,
            "algorithm": "TorchRL SAC",
            "actor_spec": self.spec,
            "settings": self.settings,
            "loss": self.loss.state_dict(),
            "actor_optimizer": self._optimizer_state(self.actor_optimizer),
            "critic_optimizer": self._optimizer_state(self.critic_optimizer),
            "alpha_optimizer": None if self.alpha_optimizer is None else self._optimizer_state(self.alpha_optimizer),
            "gradient_updates": self.gradient_updates,
            "actor_updates": self.actor_updates,
            "alpha_updates": self.alpha_updates,
            "target_updates": self.target_updates,
            "target_updater": self.target_updater.state_dict(),
        }
        if self._update_schedule is not None:
            result["update_schedule"] = dict(self._update_schedule)
        if include_replay and len(self.replay):
            result["replay"] = _pack_replay(self.replay.state_dict())
        return result

    def _optimizer_state(self, optimizer: torch.optim.Optimizer) -> dict[str, Any]:
        # CUDA-graph mode keeps Adam capturable (device step counters). Saved
        # checkpoints use the ordinary layout so any learner can resume them.
        state = optimizer.state_dict()
        if self._graph is not None:
            from .cuda_graph_update import portable_optimizer_state
            state = portable_optimizer_state(state)
        return state

    def load_state_dict(self, state: Mapping[str, Any], restore_replay: bool = True) -> bool:
        schema = state.get("schema_version")
        if schema not in (1, 2, 3) or state.get("algorithm") != "TorchRL SAC":
            raise ValueError("Unsupported SAC checkpoint")
        if state.get("actor_spec") != self.spec or _normalized_settings(state["settings"]) != self.settings:
            raise ValueError("SAC checkpoint architecture/settings differ from this run")
        self.loss.load_state_dict(state["loss"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        if self.alpha_optimizer is not None:
            if state.get("alpha_optimizer") is None:
                raise ValueError("Entropy optimizer is missing from the SAC checkpoint")
            self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        elif state.get("alpha_optimizer") is not None:
            raise ValueError("Fixed-alpha mode does not match this SAC checkpoint")
        if self._graph is not None:
            self._graph.prepare_optimizers()
        self.gradient_updates = int(state["gradient_updates"])
        if schema == 1:
            self.actor_updates = self.target_updates = self.gradient_updates
            self.alpha_updates = self.gradient_updates if self.alpha_optimizer is not None else 0
        else:
            self.actor_updates = int(state["actor_updates"])
            self.alpha_updates = int(state["alpha_updates"])
            self.target_updates = int(state["target_updates"])
            self.target_updater.load_state_dict(state["target_updater"])
        self._update_schedule = None
        if schema == 3:
            segment = state.get("update_schedule")
            names = ("start_update", "actor_updates", "alpha_updates", "target_updates")
            if not isinstance(segment, Mapping) or set(segment) != set(names):
                raise ValueError("Checkpoint update schedule is missing or invalid")
            if any(isinstance(segment[name], bool) or not isinstance(segment[name], int)
                   or segment[name] < 0 for name in names):
                raise ValueError("Checkpoint update schedule has invalid counters")
            if (segment["start_update"] > self.gradient_updates or
                    any(segment[name] > segment["start_update"] for name in names[1:]) or
                    segment["alpha_updates"] != (segment["actor_updates"] if self.alpha_optimizer is not None else 0)):
                raise ValueError("Checkpoint update schedule counters are inconsistent")
            self._update_schedule = dict(segment)
        segment = self._update_schedule or dict(start_update=0, actor_updates=0,
                                               alpha_updates=0, target_updates=0)
        expected_actor = (segment["actor_updates"] + self.gradient_updates // self.policy_update_interval
                          - segment["start_update"] // self.policy_update_interval)
        expected_alpha = expected_actor if self.alpha_optimizer is not None else 0
        expected_target = (segment["target_updates"] + self.gradient_updates // self.target_update_interval
                           - segment["start_update"] // self.target_update_interval)
        if self.gradient_updates < 0 or (self.actor_updates, self.alpha_updates, self.target_updates) != (
                expected_actor, expected_alpha, expected_target):
            raise ValueError("Checkpoint optimizer/target counters are inconsistent")
        self._bound_alpha()
        self.reset_replay()
        restored = restore_replay and "replay" in state
        if restored:
            self.replay.load_state_dict(_unpack_replay(state["replay"], self.replay_device))
        return bool(restored)


__all__ = ["SACAgent", "actor_spec", "build_actor", "actor_from_spec", "actor_action"]
