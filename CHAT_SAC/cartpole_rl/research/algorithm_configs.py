"""Algorithm configuration and supported live controls, without tensor imports.

Algorithm selection and network architecture are fixed for the lifetime of a
run. Only the explicitly listed fields can be changed through live controls.
``actor_hidden_sizes``/``critic_hidden_sizes`` are keyword-only optional
overrides of ``hidden_sizes`` (``None`` inherits it), so legacy positional
construction keeps its meaning.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math

from .network_architectures import normalize_override

ALGORITHM_NAMES = ("sac", "ppo", "td3", "tqc", "sac_lexicographic", "d3po")
# Learn from fresh rollouts that are discarded after one update.
ON_POLICY_ALGORITHMS = frozenset({"ppo", "d3po"})


def algorithm_label(name):
    if name not in ALGORITHM_NAMES:
        raise ValueError(f"Unknown algorithm {name!r}; choose {', '.join(ALGORITHM_NAMES)}")
    return {"sac_lexicographic": "SAC · lexicographic", "d3po": "D3PO"}.get(name, name.upper())


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _finite(value, name, minimum=None, maximum=None, strict_min=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and (value <= minimum if strict_min else value < minimum):
        raise ValueError(f"{name} must be {'>' if strict_min else '>='} {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")


ARCHITECTURE_FIELDS = ("hidden_sizes", "actor_hidden_sizes", "critic_hidden_sizes")


def _normalize_architecture(settings):
    # Containers only; content is validated in validate() so that construction
    # of an invalid authored config still reports a clear message there.
    if isinstance(settings.hidden_sizes, (list, tuple)):
        object.__setattr__(settings, "hidden_sizes", tuple(settings.hidden_sizes))
    for name in ("actor_hidden_sizes", "critic_hidden_sizes"):
        value = getattr(settings, name)
        if isinstance(value, (list, tuple)):
            object.__setattr__(settings, name, tuple(value))


def _validate_architecture(settings):
    if not isinstance(settings.hidden_sizes, tuple) or not settings.hidden_sizes:
        raise ValueError("hidden_sizes cannot be empty")
    for width in settings.hidden_sizes:
        _integer(width, "network width")
    for name in ("actor_hidden_sizes", "critic_hidden_sizes"):
        value = getattr(settings, name)
        if value is not None and not isinstance(value, tuple):
            raise ValueError(f"{name} must be a list of positive integers or null")
        normalize_override(value, name)


@dataclass(frozen=True)
class SACConfig:
    hidden_sizes: tuple[int, ...] = (128, 128)
    learning_rate: float = 3e-4
    actor_learning_rate: float | None = None
    critic_learning_rate: float | None = None
    alpha_learning_rate: float | None = None
    # Defaults retain the v3.0 learner when reading an old saved config.
    # New-run presets explicitly select the additional mechanisms.
    lr_schedule: str = "constant"
    lr_plateau_factor: float = 0.5
    lr_plateau_patience: int = 5
    lr_plateau_cooldown: int = 2
    lr_plateau_min_delta: float = 1.0
    lr_min_factor: float = 0.1
    lr_plateau_grace_evaluations: int = 2
    lr_schedule_alpha: bool = False
    lr_restart_on_stage_change: bool = True
    actor_scale_mode: str = "softplus"
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    policy_update_interval: int = 1
    target_update_interval: int = 1
    gamma: float = 0.9994988714245354
    tau: float = 0.005
    alpha_init: float = 0.2
    min_alpha: float | None = None
    max_alpha: float | None = None
    fixed_alpha: bool = False
    target_entropy: str | float = "auto"
    batch_size: int = 1024
    replay_capacity: int = 300000
    replay_device: str = "same"
    max_grad_norm: float | None = 10.0
    actor_hidden_sizes: tuple[int, ...] | None = field(default=None, kw_only=True)
    critic_hidden_sizes: tuple[int, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self):
        _normalize_architecture(self)

    def validate(self):
        _validate_architecture(self)
        _finite(self.learning_rate, "learning_rate", 0, strict_min=True)
        for name in ("actor_learning_rate", "critic_learning_rate", "alpha_learning_rate"):
            if getattr(self, name) is not None:
                _finite(getattr(self, name), name, 0, strict_min=True)
        if self.lr_schedule not in ("constant", "plateau"):
            raise ValueError("lr_schedule must be constant or plateau")
        _finite(self.lr_plateau_factor, "lr_plateau_factor", 0, 1, True)
        if self.lr_plateau_factor == 1:
            raise ValueError("lr_plateau_factor must be less than 1")
        for name in ("lr_plateau_patience", "lr_plateau_cooldown", "lr_plateau_grace_evaluations"):
            _integer(getattr(self, name), name, 0)
        _finite(self.lr_plateau_min_delta, "lr_plateau_min_delta", 0)
        _finite(self.lr_min_factor, "lr_min_factor", 0, 1, True)
        for name in ("lr_schedule_alpha", "lr_restart_on_stage_change"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        if self.actor_scale_mode not in ("softplus", "bounded_log_std"):
            raise ValueError("actor_scale_mode must be softplus or bounded_log_std")
        # exp(log_std) and its square must remain representable in float32.
        _finite(self.log_std_min, "log_std_min", -40, 40)
        _finite(self.log_std_max, "log_std_max", -40, 40)
        if self.log_std_min >= self.log_std_max:
            raise ValueError("log_std_min must be less than log_std_max")
        _integer(self.policy_update_interval, "policy_update_interval")
        _integer(self.target_update_interval, "target_update_interval")
        _finite(self.gamma, "gamma", 0, 1, True)
        _finite(self.tau, "tau", 0, 1, True)
        _finite(self.alpha_init, "alpha_init", 0, strict_min=True)
        for name in ("min_alpha", "max_alpha"):
            if getattr(self, name) is not None:
                _finite(getattr(self, name), name, 0, strict_min=True)
        if self.min_alpha is not None and self.alpha_init < self.min_alpha:
            raise ValueError("alpha_init must be >= min_alpha")
        if self.max_alpha is not None and self.alpha_init > self.max_alpha:
            raise ValueError("alpha_init must be <= max_alpha")
        if not isinstance(self.fixed_alpha, bool):
            raise ValueError("fixed_alpha must be boolean")
        if self.target_entropy != "auto":
            _finite(self.target_entropy, "target_entropy")
        _integer(self.batch_size, "batch_size")
        _integer(self.replay_capacity, "replay_capacity", self.batch_size)
        if self.replay_device not in ("same", "cpu", "cuda") and not self.replay_device.startswith("cuda:"):
            raise ValueError("replay_device must be same, cpu or cuda[:index]")
        if self.max_grad_norm is not None:
            _finite(self.max_grad_norm, "max_grad_norm", 0, strict_min=True)


@dataclass(frozen=True)
class _PolicyConfig:
    hidden_sizes: tuple[int, ...] = (128, 128)
    learning_rate: float = 3e-4
    actor_learning_rate: float | None = None
    critic_learning_rate: float | None = None
    lr_schedule: str = "constant"
    lr_plateau_factor: float = 0.5
    lr_plateau_patience: int = 5
    lr_plateau_cooldown: int = 2
    lr_plateau_min_delta: float = 1.0
    lr_min_factor: float = 0.1
    lr_plateau_grace_evaluations: int = 2
    lr_restart_on_stage_change: bool = True
    gamma: float = 0.9994988714245354
    batch_size: int = 1024
    max_grad_norm: float | None = 10.0
    actor_hidden_sizes: tuple[int, ...] | None = field(default=None, kw_only=True)
    critic_hidden_sizes: tuple[int, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self):
        _normalize_architecture(self)

    def validate(self):
        _validate_architecture(self)
        _finite(self.learning_rate, "learning_rate", 0, strict_min=True)
        for name in ("actor_learning_rate", "critic_learning_rate"):
            value = getattr(self, name)
            if value is not None:
                _finite(value, name, 0, strict_min=True)
        if self.lr_schedule not in ("constant", "plateau"):
            raise ValueError("lr_schedule must be constant or plateau")
        _finite(self.lr_plateau_factor, "lr_plateau_factor", 0, 1, True)
        if self.lr_plateau_factor == 1:
            raise ValueError("lr_plateau_factor must be less than 1")
        for name in ("lr_plateau_patience", "lr_plateau_cooldown", "lr_plateau_grace_evaluations"):
            _integer(getattr(self, name), name, 0)
        _finite(self.lr_plateau_min_delta, "lr_plateau_min_delta", 0)
        _finite(self.lr_min_factor, "lr_min_factor", 0, 1, True)
        if not isinstance(self.lr_restart_on_stage_change, bool):
            raise ValueError("lr_restart_on_stage_change must be boolean")
        _finite(self.gamma, "gamma", 0, 1)
        _integer(self.batch_size, "batch_size")
        if self.max_grad_norm is not None:
            _finite(self.max_grad_norm, "max_grad_norm", 0, strict_min=True)
        return self


@dataclass(frozen=True)
class TD3Config(_PolicyConfig):
    tau: float = 0.005
    policy_update_interval: int = 2
    exploration_noise: float = 0.1
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5
    replay_capacity: int = 300000
    replay_device: str = "same"

    def validate(self):
        super().validate()
        _finite(self.tau, "tau", 0, 1, True)
        _integer(self.policy_update_interval, "policy_update_interval")
        for name in ("exploration_noise", "target_policy_noise", "target_noise_clip"):
            _finite(getattr(self, name), name, 0)
        _integer(self.replay_capacity, "replay_capacity", self.batch_size)
        if not isinstance(self.replay_device, str) or (self.replay_device not in ("same", "cpu", "cuda") and not self.replay_device.startswith("cuda:")):
            raise ValueError("replay_device must be same, cpu, cuda or cuda:index")
        return self


@dataclass(frozen=True)
class PPOConfig(_PolicyConfig):
    max_grad_norm: float | None = 0.5
    actor_scale_mode: str = "softplus"
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    gae_lambda: float = 0.995
    clip_epsilon: float = 0.2
    value_clip: float | None = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.0
    normalize_advantage: bool = True
    target_kl: float | None = 0.03
    epochs: int = 10
    rollout_steps: int = 512

    def validate(self):
        super().validate()
        if self.actor_scale_mode not in ("softplus", "bounded_log_std"):
            raise ValueError("Unsupported PPO actor_scale_mode")
        _finite(self.log_std_min, "log_std_min", -40, 40)
        _finite(self.log_std_max, "log_std_max", -40, 40)
        if self.log_std_min >= self.log_std_max:
            raise ValueError("log_std_min must be less than log_std_max")
        _finite(self.gae_lambda, "gae_lambda", 0, 1)
        _finite(self.clip_epsilon, "clip_epsilon", 0, 1, True)
        for name in ("value_clip", "target_kl"):
            value = getattr(self, name)
            if value is not None:
                _finite(value, name, 0, strict_min=True)
        _finite(self.value_coefficient, "value_coefficient", 0)
        _finite(self.entropy_coefficient, "entropy_coefficient", 0)
        if not isinstance(self.normalize_advantage, bool):
            raise ValueError("normalize_advantage must be boolean")
        _integer(self.epochs, "epochs")
        _integer(self.rollout_steps, "rollout_steps")
        return self


@dataclass(frozen=True)
class D3POConfig(PPOConfig):
    """Decomposed, Diversity-Driven Policy Optimization (Ambadkar et al., 2026).

    PPO with a preference-conditioned policy pi(a | s, w) and a multi-head value
    V(s, w) with one head per reward objective (``reward.objectives``). Each
    objective's clipped surrogate is computed on its own advantage and only then
    weighted by the preference w ("late-stage weighting"). A diversity term makes
    the policy change by ``diversity_scale * |w - w'|_1`` (in KL) between nearby
    preferences. Defaults follow the paper; ``value_clip`` is off (plain MSE).
    """
    value_clip: float | None = None
    diversity_coefficient: float = 0.01
    diversity_scale: float = 1.0
    preference_noise: float = 0.05
    preference_concentration: float = 1.0
    evaluation_preference: tuple[float, ...] | None = None
    # "advantage": each objective's advantages / their own std (the paper). "return": centred
    # advantages / the std of that objective's returns, so an objective that is constant for most
    # steps does not turn value-fit noise into a full-size gradient.
    advantage_scale: str = "advantage"
    # Minimum weight of each objective in every sampled preference (null: none). Training
    # preferences are floor + (1 - sum(floor)) * Dirichlet, so e.g. goal-reaching objectives
    # always keep priority over effort and smoothness.
    preference_floor: tuple[float, ...] | None = None

    def __post_init__(self):
        super().__post_init__()
        for name in ("evaluation_preference", "preference_floor"):
            if isinstance(getattr(self, name), list):
                object.__setattr__(self, name, tuple(getattr(self, name)))

    def validate(self):
        super().validate()
        _finite(self.diversity_coefficient, "diversity_coefficient", 0)
        _finite(self.diversity_scale, "diversity_scale", 0)
        _finite(self.preference_noise, "preference_noise", 0, 1)
        _finite(self.preference_concentration, "preference_concentration", 0, strict_min=True)
        if self.advantage_scale not in ("advantage", "return"):
            raise ValueError("advantage_scale must be advantage or return")
        floor = self.preference_floor
        if floor is not None:
            if not isinstance(floor, tuple) or not floor:
                raise ValueError("preference_floor must be a list of nonnegative weights or null")
            for weight in floor:
                _finite(weight, "preference_floor weight", 0)
            if sum(floor) >= 1:
                raise ValueError("preference_floor weights must sum to less than 1")
        value = self.evaluation_preference
        if value is not None:
            if not isinstance(value, tuple) or not value:
                raise ValueError("evaluation_preference must be a list of nonnegative weights or null")
            for weight in value:
                _finite(weight, "evaluation_preference weight", 0)
            if sum(value) <= 0:
                raise ValueError("evaluation_preference needs a positive weight")
        return self

    def preference_for(self, count: int) -> tuple[float, ...]:
        """The evaluation preference normalized onto the simplex (equal weights by default)."""
        if self.evaluation_preference is None:
            return tuple(1.0 / count for _ in range(count))
        if len(self.evaluation_preference) != count:
            raise ValueError(f"d3po.evaluation_preference has {len(self.evaluation_preference)} weights, "
                             f"but reward.objectives defines {count} objectives")
        total = float(sum(self.evaluation_preference))
        return tuple(float(weight) / total for weight in self.evaluation_preference)

    def check_floor(self, count: int) -> None:
        if self.preference_floor is not None and len(self.preference_floor) != count:
            raise ValueError(f"d3po.preference_floor has {len(self.preference_floor)} weights, "
                             f"but reward.objectives defines {count} objectives")


@dataclass(frozen=True)
class TQCConfig(SACConfig):
    num_critics: int = 2
    num_quantiles: int = 25
    top_quantiles_to_drop_per_net: int = 2
    quantile_huber_kappa: float = 1.0

    def validate(self):
        super().validate()
        _integer(self.num_critics, "num_critics")
        _integer(self.num_quantiles, "num_quantiles", 2)
        _integer(self.top_quantiles_to_drop_per_net, "top_quantiles_to_drop_per_net", 0)
        if self.top_quantiles_to_drop_per_net >= self.num_quantiles:
            raise ValueError("TQC must retain at least one quantile per critic")
        _finite(self.quantile_huber_kappa, "quantile_huber_kappa", 0, strict_min=True)
        return self


_LR_FIELDS = frozenset({
    "actor_learning_rate", "critic_learning_rate", "lr_schedule",
    "lr_plateau_factor", "lr_plateau_patience", "lr_plateau_cooldown",
    "lr_plateau_min_delta", "lr_min_factor", "lr_plateau_grace_evaluations",
    "lr_restart_on_stage_change",
})
SAC_RUNTIME_FIELDS = _LR_FIELDS | {
    "alpha_learning_rate", "gamma", "tau", "max_grad_norm", "target_entropy",
    "batch_size", "policy_update_interval", "target_update_interval", "lr_schedule_alpha",
}
TD3_RUNTIME_FIELDS = _LR_FIELDS | {
    "gamma", "tau", "max_grad_norm", "batch_size", "policy_update_interval",
    "exploration_noise", "target_policy_noise", "target_noise_clip",
}
PPO_RUNTIME_FIELDS = _LR_FIELDS | {
    "gamma", "max_grad_norm", "batch_size", "gae_lambda", "clip_epsilon", "value_clip",
    "value_coefficient", "entropy_coefficient", "normalize_advantage", "target_kl",
    "epochs", "rollout_steps",
}
TQC_RUNTIME_FIELDS = SAC_RUNTIME_FIELDS | {"top_quantiles_to_drop_per_net", "quantile_huber_kappa"}
D3PO_RUNTIME_FIELDS = PPO_RUNTIME_FIELDS | {
    "diversity_coefficient", "diversity_scale", "preference_noise", "preference_concentration",
    "advantage_scale",
}


def runtime_fields(algorithm):
    algorithm_label(algorithm)
    return {"sac": SAC_RUNTIME_FIELDS, "ppo": PPO_RUNTIME_FIELDS,
            "td3": TD3_RUNTIME_FIELDS, "tqc": TQC_RUNTIME_FIELDS,
            "sac_lexicographic": SAC_RUNTIME_FIELDS, "d3po": D3PO_RUNTIME_FIELDS}[algorithm]


def optimization_fields(algorithm):
    fields = runtime_fields(algorithm)
    return fields if algorithm in ON_POLICY_ALGORITHMS else fields | {"updates_per_batch"}


ALGORITHM_CONFIG_TYPES = {"sac": SACConfig, "ppo": PPOConfig, "td3": TD3Config,
                          "tqc": TQCConfig, "sac_lexicographic": SACConfig, "d3po": D3POConfig}


# --------------------------------------------------------------------------
# Presentation metadata: which settings every algorithm shares, and groups.
# Pure data for editors and documentation; it never changes a configuration.
# --------------------------------------------------------------------------

def _field_names(cls):
    from dataclasses import fields as _fields
    return tuple(item.name for item in _fields(cls))


# Settings every algorithm has, with the same meaning (in field order).
SHARED_FIELDS = tuple(name for name in _field_names(SACConfig)
                      if all(name in _field_names(cls) for cls in ALGORITHM_CONFIG_TYPES.values()))

# Group title -> member fields. Shared groups first, then algorithm-specific ones.
FIELD_GROUPS = {
    "Networks": ("hidden_sizes", "actor_hidden_sizes", "critic_hidden_sizes"),
    "Optimization": ("learning_rate", "actor_learning_rate", "critic_learning_rate", "batch_size",
                     "max_grad_norm", "gamma"),
    "Learning-rate schedule": ("lr_schedule", "lr_plateau_factor", "lr_plateau_patience", "lr_plateau_cooldown",
                               "lr_plateau_min_delta", "lr_min_factor", "lr_plateau_grace_evaluations",
                               "lr_restart_on_stage_change"),
    "Policy distribution": ("actor_scale_mode", "log_std_min", "log_std_max"),
    "Entropy temperature": ("alpha_init", "min_alpha", "max_alpha", "fixed_alpha", "target_entropy",
                            "alpha_learning_rate", "lr_schedule_alpha"),
    "Target networks & update cadence": ("tau", "policy_update_interval", "target_update_interval"),
    "Replay buffer": ("replay_capacity", "replay_device"),
    "Exploration & target smoothing": ("exploration_noise", "target_policy_noise", "target_noise_clip"),
    "Quantile critics": ("num_critics", "num_quantiles", "top_quantiles_to_drop_per_net", "quantile_huber_kappa"),
    "Rollouts & advantages": ("rollout_steps", "epochs", "gae_lambda", "normalize_advantage", "advantage_scale"),
    "Clipped objective": ("clip_epsilon", "value_clip", "value_coefficient", "entropy_coefficient", "target_kl"),
    "Preferences & diversity": ("diversity_coefficient", "diversity_scale", "preference_noise",
                                "preference_concentration", "preference_floor", "evaluation_preference"),
}
GROUP_HELP = {
    "Networks": "Hidden layer widths of the actor and the critic/value network; fixed for a run.",
    "Optimization": "Adam step sizes, samples per gradient step, gradient clipping and the discount.",
    "Learning-rate schedule": "Optional plateau schedule that lowers the learning rates when evaluation stalls.",
    "Policy distribution": "How the stochastic policy's action noise (its standard deviation) is parameterized.",
    "Entropy temperature": "SAC's exploration bonus and its automatic tuning towards a target entropy.",
    "Target networks & update cadence": "Slowly-following target networks and how often actor/targets update.",
    "Replay buffer": "Off-policy memory of past transitions that every update samples from.",
    "Exploration & target smoothing": "TD3's action noise while collecting and its target-policy smoothing.",
    "Quantile critics": "TQC's distributional critics and how many optimistic quantiles are dropped.",
    "Rollouts & advantages": "Fresh on-policy rollouts, how often each is reused and how advantages are estimated.",
    "Clipped objective": "PPO's clipped surrogate, value loss, entropy bonus and KL early stop.",
    "Preferences & diversity": "D3PO: preference sampling per episode, the diversity regularizer and the "
                               "preference the evaluated policy uses.",
}
SHARED_GROUPS = tuple(group for group, members in FIELD_GROUPS.items()
                      if any(name in SHARED_FIELDS for name in members))


def field_group(name):
    """Title of the group a setting belongs to (ValueError for an unknown setting)."""
    for group, members in FIELD_GROUPS.items():
        if name in members:
            return group
    raise ValueError(f"No group for algorithm setting {name!r}")


def algorithm_specific_fields(algorithm):
    """Settings of ``algorithm`` that not every algorithm has (in field order)."""
    algorithm_label(algorithm)
    return tuple(name for name in _field_names(ALGORITHM_CONFIG_TYPES[algorithm]) if name not in SHARED_FIELDS)


def shared_default_differences(algorithm):
    """{setting: (usual default, this algorithm's default)} for shared settings whose
    default for ``algorithm`` differs from the one most algorithms use."""
    algorithm_label(algorithm)
    defaults = {name: cls() for name, cls in ALGORITHM_CONFIG_TYPES.items()}
    result = {}
    for name in SHARED_FIELDS:
        values = [getattr(value, name) for value in defaults.values()]
        usual = max(values, key=values.count)
        own = getattr(defaults[algorithm], name)
        if own != usual:
            result[name] = (usual, own)
    return result
