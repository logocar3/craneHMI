"""Policy-collapse protection: validated settings and the evaluation suite (no Torch).

``policy_protection`` keeps a *best verified* policy that only a promotion gate
can replace. Candidates are frozen snapshots of the training actor, evaluated
deterministically on a versioned multi-scenario suite (development seeds,
fixed and paired), and confirmed on fresh seeds before promotion. A protected
replay reservoir and confirmed-regression rollback reduce forgetting in the
training policy itself. Everything is disabled by default; disabled settings
are omitted from saved configurations, so existing configuration hashes stay
unchanged. See docs/POLICY_PROTECTION.md.

The scenario suite defaults to the run's own training plan: one group per
learning-schedule stage, friction-curriculum level or staged-curriculum stage.
Physical ranges therefore come from the experiment's configuration, never from
guesses. Explicit groups may take any stage as their base and override its
plant parameters, randomization ranges and episode settings.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import hashlib
import json
import math
from numbers import Integral, Real
from typing import Any, Mapping

SUITE_ENGINE_VERSION = 1
SEED_LIMIT = 2 ** 32  # The simulator's counter RNG uses the low 32 bits of a seed.
_HISTORY_FIELDS = ("history_length", "history_stride", "recent_action_steps", "reward_history_steps", "include_time",
                   "task", "reward_inputs")


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"policy_protection.{name} must be an integer >= {minimum}")
    return int(value)


def _number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"policy_protection.{name} must be a finite number")
    if minimum is not None and value < minimum:
        raise ValueError(f"policy_protection.{name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"policy_protection.{name} must be <= {maximum}")
    return float(value)


def _boolean(value, name):
    if not isinstance(value, bool):
        raise ValueError(f"policy_protection.{name} must be true or false")
    return value


def _names(value, name):
    if value is None:
        return None
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise ValueError(f"policy_protection.{name} must be a list of scenario names or null (automatic)")
    result = tuple(value)
    if any(not isinstance(item, str) or not item.strip() for item in result) or len(set(result)) != len(result):
        raise ValueError(f"policy_protection.{name} must contain distinct nonempty names")
    return result


def _construct(cls, values, name):
    if isinstance(values, cls):
        return values
    if values is None:
        return cls()
    if not isinstance(values, Mapping):
        raise ValueError(f"policy_protection.{name} must be a mapping")
    unknown = set(values) - {item.name for item in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown policy_protection.{name} settings: {sorted(unknown)}")
    return cls(**dict(values))


def _plain(value):
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


@dataclass(frozen=True)
class ProtectionScenario:
    """One evaluation group. ``stage`` selects the training stage used as its base."""

    name: str
    stage: int | None = None
    simulator: Mapping = field(default_factory=dict)
    randomization: Mapping | None = None   # None keeps the base stage's ranges; {} removes them
    environment: Mapping = field(default_factory=dict)
    episodes: int | None = None            # None: an equal share of development_episodes

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or any(c in self.name for c in "/\\:"):
            raise ValueError("Every policy_protection scenario needs a nonempty name without / \\ :")
        object.__setattr__(self, "name", self.name.strip())
        if self.stage is not None:
            _integer(self.stage, f"scenarios[{self.name}].stage")
        for key in ("simulator", "environment"):
            value = getattr(self, key)
            if not isinstance(value, Mapping):
                raise ValueError(f"policy_protection scenario {self.name}: {key} must be a mapping")
            object.__setattr__(self, key, dict(value))
        if self.randomization is not None:
            if not isinstance(self.randomization, Mapping):
                raise ValueError(f"policy_protection scenario {self.name}: randomization must be a mapping or null")
            object.__setattr__(self, "randomization", _plain(self.randomization))
        locked = set(self.environment) & set(_HISTORY_FIELDS)
        if locked:
            raise ValueError(f"policy_protection scenario {self.name}: {sorted(locked)} are part of the policy's "
                             "observation layout and cannot differ between scenarios")
        if self.episodes is not None:
            _integer(self.episodes, f"scenarios[{self.name}].episodes", 1)

    def to_dict(self):
        result = {"name": self.name}
        if self.stage is not None:
            result["stage"] = self.stage
        for key in ("simulator", "environment"):
            if getattr(self, key):
                result[key] = _plain(getattr(self, key))
        if self.randomization is not None:
            result["randomization"] = _plain(self.randomization)
        if self.episodes is not None:
            result["episodes"] = self.episodes
        return result


@dataclass(frozen=True)
class ProtectionEvaluationConfig:
    development_episodes: int = 200
    confirmation_episodes: int = 200
    fixed_seed: int = 41071
    confirmation_seed: int = 91073
    min_group_episodes: int = 10
    scenarios: tuple = ()                    # empty: one group per training stage (automatic)
    protected_groups: tuple | None = None    # null: groups the verified best has mastered
    baseline_groups: tuple | None = None     # null: the first group
    target_groups: tuple | None = None       # null: all groups
    critical_groups: tuple | None = None     # null: all groups (safety limits)
    protect_threshold: float = 0.3           # automatic protection: reference (best) success >= this
    protect_return_progress: float = 0.1     # return metric: protect once the best reached this progress
    suite_version: int = 1

    def __post_init__(self):
        for name in ("development_episodes", "confirmation_episodes", "min_group_episodes", "suite_version"):
            _integer(getattr(self, name), f"evaluation.{name}", 1)
        for name in ("fixed_seed", "confirmation_seed"):
            if _integer(getattr(self, name), f"evaluation.{name}") >= SEED_LIMIT:
                raise ValueError(f"policy_protection.evaluation.{name} must be < 2**32")
        scenarios = self.scenarios
        if isinstance(scenarios, (str, bytes, Mapping)) or not isinstance(scenarios, (list, tuple)):
            raise ValueError("policy_protection.evaluation.scenarios must be a list (empty: automatic)")
        scenarios = tuple(item if isinstance(item, ProtectionScenario) else
                          _construct(ProtectionScenario, item, "evaluation.scenarios[]") for item in scenarios)
        names = [item.name for item in scenarios]
        if len(set(names)) != len(names):
            raise ValueError("policy_protection.evaluation.scenarios need distinct names")
        object.__setattr__(self, "scenarios", scenarios)
        for name in ("protected_groups", "baseline_groups", "target_groups", "critical_groups"):
            object.__setattr__(self, name, _names(getattr(self, name), f"evaluation.{name}"))
        _number(self.protect_threshold, "evaluation.protect_threshold", 0, 1)
        _number(self.protect_return_progress, "evaluation.protect_return_progress", 0, 1)

    def to_dict(self):
        result = asdict(self)
        result["scenarios"] = [item.to_dict() for item in self.scenarios]
        for name in ("protected_groups", "baseline_groups", "target_groups", "critical_groups"):
            if result[name] is not None:
                result[name] = list(result[name])
        return result


@dataclass(frozen=True)
class ProtectionPromotionConfig:
    # Defaults protect *progress* during learning: a policy is verified once it is clearly better than
    # the previous verified one. Deployment readiness is judged separately (checkpoint.deploy_*).
    # success: success rate decides (then effort). return: mean evaluation return decides alone, as
    # *progress* = (return - untrained return) / (perfect-episode return - untrained return); success is
    # only reported (protect_threshold and min_baseline_success are not used).
    metric: str = "success"
    min_return_improvement: float = 0.02      # return metric: progress gain needed to replace the best
    max_group_return_regression: float = 0.05  # return metric: progress loss allowed on protected groups
    min_baseline_success: float = 0.2         # floor for the first verified policy
    max_group_success_regression: float = 0.03
    max_group_safety_regression: float = 0.1  # allowed increase of the violation rate vs the verified best
    max_critical_violation_rate: float = 1.0  # absolute violation-rate cap (1 = none; safety is relative)
    min_target_improvement: float = 0.02      # absolute success-rate points
    allow_effort_tiebreaker: bool = True
    min_effort_improvement: float = 0.05      # relative reduction of mean squared voltage
    improvement_confidence: float = 0.0       # paired-bootstrap P(improvement); 0 disables
    require_confirmation: bool = True
    confirmation_margin: float = 0.05         # extra tolerance for fresh confirmation seeds
    keep_provisional: bool = True             # keep a best *unverified* pair until one verifies

    def __post_init__(self):
        for name in ("min_baseline_success", "max_group_success_regression", "max_group_safety_regression",
                     "max_critical_violation_rate", "min_target_improvement", "confirmation_margin"):
            _number(getattr(self, name), f"promotion.{name}", 0, 1)
        _number(self.min_effort_improvement, "promotion.min_effort_improvement", 0, 1)
        if self.metric not in ("success", "return"):
            raise ValueError("policy_protection.promotion.metric must be 'success' or 'return'")
        _number(self.min_return_improvement, "promotion.min_return_improvement", 0, 1)
        _number(self.max_group_return_regression, "promotion.max_group_return_regression", 0, 1)
        _number(self.improvement_confidence, "promotion.improvement_confidence", 0, 0.999)
        for name in ("allow_effort_tiebreaker", "require_confirmation", "keep_provisional"):
            _boolean(getattr(self, name), f"promotion.{name}")


@dataclass(frozen=True)
class ProtectionCheckpointConfig:
    keep_recent_training: int = 5   # stable full recovery checkpoints kept besides the verified best
    save_deployment: bool = True    # write deploy/best_verified_policy.pt for deployable verified policies
    deploy_min_success: float = 0.85         # deployable: success on every baseline group >= this ...
    deploy_max_violation_rate: float = 0.0   # ... and violation rate on every critical group <= this

    def __post_init__(self):
        _integer(self.keep_recent_training, "checkpoint.keep_recent_training", 1)
        _boolean(self.save_deployment, "checkpoint.save_deployment")
        _number(self.deploy_min_success, "checkpoint.deploy_min_success", 0, 1)
        _number(self.deploy_max_violation_rate, "checkpoint.deploy_max_violation_rate", 0, 1)


@dataclass(frozen=True)
class ProtectedReplayConfig:
    enabled: bool = True
    sample_fraction: float = 0.20
    max_transitions: int = 200_000
    staging_transitions: int = 65_536   # strided copy of every running episode, kept until it ends
    harvest_every_steps: int = 64       # control steps between moves of finished successes to the store
    stratify_by_stage: bool = True

    def __post_init__(self):
        _boolean(self.enabled, "protected_replay.enabled")
        _number(self.sample_fraction, "protected_replay.sample_fraction", 0, 0.9)
        _integer(self.max_transitions, "protected_replay.max_transitions", 1)
        _integer(self.staging_transitions, "protected_replay.staging_transitions", 1)
        _integer(self.harvest_every_steps, "protected_replay.harvest_every_steps", 1)
        _boolean(self.stratify_by_stage, "protected_replay.stratify_by_stage")


@dataclass(frozen=True)
class ProtectionRegressionConfig:
    enabled: bool = True
    success_drop_absolute: float = 0.10
    return_drop: float = 0.10           # return metric: regression = progress this far below the best
    confirmation_checks: int = 2
    rollback_learning_rate_factor: float = 0.5
    cooldown_transitions: int = 500_000
    max_rollbacks_per_run: int = 10
    use_provisional: bool = True    # before a policy verifies, guard the best unverified one

    def __post_init__(self):
        _boolean(self.enabled, "regression.enabled")
        _boolean(self.use_provisional, "regression.use_provisional")
        _number(self.success_drop_absolute, "regression.success_drop_absolute", 0, 1)
        _number(self.return_drop, "regression.return_drop", 0, 1)
        _integer(self.confirmation_checks, "regression.confirmation_checks", 1)
        factor = _number(self.rollback_learning_rate_factor, "regression.rollback_learning_rate_factor", 0, 1)
        if factor <= 0:
            raise ValueError("policy_protection.regression.rollback_learning_rate_factor must be > 0")
        _integer(self.cooldown_transitions, "regression.cooldown_transitions")
        _integer(self.max_rollbacks_per_run, "regression.max_rollbacks_per_run")


@dataclass(frozen=True)
class ActorAnchorConfig:
    enabled: bool = False
    weight: float = 0.0
    batch_size: int = 256

    def __post_init__(self):
        _boolean(self.enabled, "actor_anchor.enabled")
        _number(self.weight, "actor_anchor.weight", 0)
        _integer(self.batch_size, "actor_anchor.batch_size", 1)


_SECTIONS = {"evaluation": ProtectionEvaluationConfig, "promotion": ProtectionPromotionConfig,
             "checkpoint": ProtectionCheckpointConfig, "protected_replay": ProtectedReplayConfig,
             "regression": ProtectionRegressionConfig, "actor_anchor": ActorAnchorConfig}


@dataclass(frozen=True)
class PolicyProtectionConfig:
    enabled: bool = False
    eval_every_transitions: int = 50_000
    evaluation: ProtectionEvaluationConfig = field(default_factory=ProtectionEvaluationConfig)
    promotion: ProtectionPromotionConfig = field(default_factory=ProtectionPromotionConfig)
    checkpoint: ProtectionCheckpointConfig = field(default_factory=ProtectionCheckpointConfig)
    protected_replay: ProtectedReplayConfig = field(default_factory=ProtectedReplayConfig)
    regression: ProtectionRegressionConfig = field(default_factory=ProtectionRegressionConfig)
    actor_anchor: ActorAnchorConfig = field(default_factory=ActorAnchorConfig)

    def __post_init__(self):
        _boolean(self.enabled, "enabled")
        _integer(self.eval_every_transitions, "eval_every_transitions", 1)
        for name, cls in _SECTIONS.items():
            object.__setattr__(self, name, _construct(cls, getattr(self, name), name))

    @classmethod
    def from_dict(cls, values):
        if isinstance(values, cls):
            return values
        if not isinstance(values, Mapping):
            raise ValueError("policy_protection must be a mapping")
        unknown = set(values) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown policy_protection settings: {sorted(unknown)}")
        return cls(**dict(values))

    def to_dict(self):
        result = {"enabled": self.enabled, "eval_every_transitions": self.eval_every_transitions}
        for name in _SECTIONS:
            value = getattr(self, name)
            result[name] = value.to_dict() if hasattr(value, "to_dict") else asdict(value)
        return result

    def validate_for(self, config) -> None:
        """Checks that need the whole experiment (algorithm, seeds, suite)."""
        if not self.enabled:
            return
        if config.on_policy and self.protected_replay.enabled:
            raise ValueError("policy_protection.protected_replay needs an off-policy algorithm (SAC, TD3, TQC); "
                             "set protected_replay.enabled: false for PPO")
        if config.on_policy and self.actor_anchor.enabled:
            raise ValueError("policy_protection.actor_anchor needs an off-policy algorithm")
        suite = build_suite(config)
        names = [scenario.name for scenario in suite]
        for key in ("protected_groups", "baseline_groups", "target_groups", "critical_groups"):
            selected = getattr(self.evaluation, key)
            unknown = [name for name in (selected or ()) if name not in names]
            if unknown:
                raise ValueError(f"policy_protection.evaluation.{key} names unknown scenarios {unknown}; "
                                 f"available: {names}")
        training = range(config.training.seed, config.training.seed + config.training.num_envs)
        development = range(self.evaluation.fixed_seed, self.evaluation.fixed_seed + suite_total(suite))
        confirmation = range(self.evaluation.confirmation_seed,
                             self.evaluation.confirmation_seed + confirmation_total(self, suite))

        def overlaps(first, second):
            return first.start < second.stop and second.start < first.stop

        for label, seeds in (("development", development), ("confirmation", confirmation)):
            if overlaps(seeds, training):
                raise ValueError(f"policy_protection {label} seeds overlap the training reset seeds "
                                 f"{training.start}..{training.stop - 1}")
        # Confirmation blocks grow upward with each confirmation; development seeds must stay below them.
        if development.stop > self.evaluation.confirmation_seed:
            raise ValueError("policy_protection development seeds must lie below evaluation.confirmation_seed "
                             f"(they end at {development.stop - 1})")


# --------------------------------------------------------------------------
# The evaluation suite
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ScenarioSpec:
    """A fully resolved evaluation group (JSON round-trippable for the evaluator)."""

    name: str
    index: int
    simulator: Any
    randomization: Mapping
    friction_scale_range: tuple | None
    environment: Any
    reward: Mapping
    episodes: int
    seed_offset: int
    stage: int | None = None

    def seeds(self, base: int) -> list[int]:
        start = base + self.seed_offset
        return list(range(start, start + self.episodes))

    def to_dict(self):
        from ..simulators.registry import simulator_to_dict
        return {"name": self.name, "index": self.index, "stage": self.stage,
                "simulator": simulator_to_dict(self.simulator), "randomization": _plain(self.randomization),
                "friction_scale_range": None if self.friction_scale_range is None else list(self.friction_scale_range),
                "environment": asdict(self.environment), "reward": _plain(self.reward),
                "episodes": self.episodes, "seed_offset": self.seed_offset}

    @classmethod
    def from_dict(cls, values):
        from ..simulators.registry import simulator_from_dict
        from .config import EnvironmentConfig
        friction = values.get("friction_scale_range")
        return cls(values["name"], int(values["index"]), simulator_from_dict(values["simulator"]),
                   dict(values.get("randomization") or {}), None if friction is None else tuple(friction),
                   EnvironmentConfig(**values["environment"]), dict(values["reward"]), int(values["episodes"]),
                   int(values["seed_offset"]), values.get("stage"))


def _stage_bases(config) -> list[dict]:
    """The training plan's stages as evaluation bases (simulator, ranges, episode, reward)."""
    from .environment_factory import active_environment, environment_settings
    from ..simulators.registry import scale_friction
    bases = []
    if config.learning_schedule.enabled:
        if config.adaptive_curriculum:
            adaptive = config.learning_schedule.adaptive
            start, extras = active_environment(config, 0)
            environment = environment_settings(config, 0)
            reward = config.reward
            current = dict(extras.get("parameter_randomization", {}))
            bases.append({"name": "adaptive_start", "simulator": start, "randomization": current,
                          "friction_scale_range": None, "environment": environment, "reward": reward.to_dict()})
            envelope = {**current, **adaptive.allowed_randomization()}
            bases.append({"name": "adaptive_envelope", "simulator": start, "randomization": envelope,
                          "friction_scale_range": None, "environment": environment, "reward": reward.to_dict()})
            return bases
        for index, stage in enumerate(config.resolved_stages):
            bases.append({"name": f"stage_{index:02d}", "simulator": stage.simulator,
                          "randomization": stage.to_dict()["randomization"], "friction_scale_range": None,
                          "environment": config.effective_environment(stage.environment),
                          "reward": stage.reward.to_dict()})
        return bases
    environment = config.effective_environment(config.environment)
    if config.staged_curriculum.enabled:
        for index in range(len(config.staged_curriculum.stages())):
            simulator, extras = active_environment(config, index)
            reward = config.staged_curriculum.reward_for_stage(index, config.simulator,
                                                               config.environment.operating_clearance)
            bases.append({"name": f"stage_{index:02d}", "simulator": simulator, "randomization": {},
                          "friction_scale_range": tuple(extras["friction_scale_range"]),
                          "environment": environment, "reward": reward.to_dict()})
        return bases
    if config.curriculum.enabled:
        for scale in config.curriculum.scales():
            bases.append({"name": f"friction_{int(round(scale * 100)):03d}",
                          "simulator": scale_friction(config.simulator, scale), "randomization": {},
                          "friction_scale_range": None, "environment": environment,
                          "reward": config.reward.to_dict()})
        return bases
    return [{"name": "baseline", "simulator": config.simulator, "randomization": {},
             "friction_scale_range": None, "environment": environment, "reward": config.reward.to_dict()}]


def build_suite(config) -> tuple[ScenarioSpec, ...]:
    """Resolve the configured (or automatic) scenario groups, validated for this experiment."""
    from ..simulators.registry import backend_for, simulator_to_dict, simulator_from_dict
    from .domain_randomization import validate_randomization
    settings = config.policy_protection.evaluation
    bases = _stage_bases(config)
    if settings.scenarios:
        groups = []
        for scenario in settings.scenarios:
            if scenario.stage is not None and scenario.stage >= len(bases):
                raise ValueError(f"policy_protection scenario {scenario.name}: stage {scenario.stage} does not exist "
                                 f"(the training plan has {len(bases)} stage(s))")
            base = (bases[scenario.stage] if scenario.stage is not None else
                    {"simulator": config.simulator, "randomization": {}, "friction_scale_range": None,
                     "environment": config.effective_environment(config.environment),
                     "reward": config.reward.to_dict()})
            groups.append((scenario, base))
    else:
        groups = [(None, base) for base in bases]
    per_group = max(settings.min_group_episodes, math.ceil(settings.development_episodes / len(groups)))
    suite, offset = [], 0
    for index, (scenario, base) in enumerate(groups):
        name = base["name"] if scenario is None else scenario.name
        simulator = base["simulator"]
        randomization = dict(base["randomization"])
        environment = base["environment"]
        episodes = per_group
        if scenario is not None:
            if scenario.simulator:
                simulator = simulator_from_dict({**simulator_to_dict(simulator), **scenario.simulator})
            if scenario.randomization is not None:
                randomization = dict(scenario.randomization)
            if scenario.environment:
                environment = config.effective_environment(replace(environment, **scenario.environment))
            episodes = scenario.episodes or per_group
        try:
            backend_for(simulator).check_config(simulator)
            randomization = validate_randomization(simulator, randomization or None)
            environment.validate(simulator)
        except (TypeError, ValueError) as error:
            raise ValueError(f"policy_protection scenario {name}: {error}") from None
        suite.append(ScenarioSpec(name, index, simulator, randomization, base["friction_scale_range"],
                                  environment, base["reward"], episodes, offset,
                                  scenario.stage if scenario is not None else
                                  (index if len(bases) > 1 or config.learning_schedule.enabled else None)))
        offset += episodes
    names = [item.name for item in suite]
    if len(set(names)) != len(names):
        raise ValueError(f"policy_protection scenario names must be distinct: {names}")
    if settings.fixed_seed + offset >= SEED_LIMIT:
        raise ValueError("policy_protection development seeds would exceed 2**32")
    return tuple(suite)


def suite_total(suite) -> int:
    return sum(item.episodes for item in suite)


def confirmation_total(settings: PolicyProtectionConfig, suite) -> int:
    """Episodes per confirmation (the confirmation budget split like the development one)."""
    per_group = max(settings.evaluation.min_group_episodes,
                    math.ceil(settings.evaluation.confirmation_episodes / max(1, len(suite))))
    return per_group * len(suite)


def confirmation_suite(settings: PolicyProtectionConfig, suite) -> tuple[ScenarioSpec, ...]:
    per_group = confirmation_total(settings, suite) // max(1, len(suite))
    return tuple(replace(item, episodes=per_group, seed_offset=index * per_group) for index, item in enumerate(suite))


def confirmation_base(settings: PolicyProtectionConfig, suite, counter: int) -> int:
    base = settings.evaluation.confirmation_seed + counter * confirmation_total(settings, suite)
    if base + confirmation_total(settings, suite) >= SEED_LIMIT:
        raise ValueError("policy_protection confirmation seeds are exhausted (2**32); "
                         "lower evaluation.confirmation_seed or confirmation_episodes")
    return base


def suite_fingerprint(config, suite=None) -> str:
    """Identity of the development suite: scenarios, seeds, metric engine and simulator version."""
    from ..simulators.registry import simulator_version
    suite = build_suite(config) if suite is None else suite
    value = {"engine": SUITE_ENGINE_VERSION, "suite_version": config.policy_protection.evaluation.suite_version,
             "fixed_seed": config.policy_protection.evaluation.fixed_seed,
             "simulator_version": simulator_version(config.simulator),
             "scenarios": [item.to_dict() for item in suite]}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()



def upright_returns(suite):
    """Return of a perfect episode per group: upright, centred and still for the whole horizon.

    Evaluated with each group's own (fixed) reward and episode length, zero history (no motion).
    None for a group whose reward cannot be evaluated there.
    """
    import numpy as np
    from .rewards import RewardConfig, RewardFunction
    result = {}
    for item in suite:
        try:
            function = RewardFunction(RewardConfig.from_dict(item.reward))
            steps = max(1, int(round(item.environment.episode_seconds / item.simulator.control_dt)))
            history = max(1, function.required_history_steps)
            step = np.arange(steps)
            # Tracking: the perfect episode hangs still at its reference (x = x_ref = 0).
            angle = np.pi if getattr(item.environment, "task", "swingup") == "tracking" else 0.0
            past = np.zeros((steps, history, 4))
            past[..., 1] = angle
            values = function.evaluate_numpy(x=np.zeros(steps), phi=np.full(steps, angle), action=np.zeros(steps),
                                             simulator=item.simulator, step=step,
                                             reward_history=past,
                                             reward_history_valid=np.full(steps, history))
            result[item.name] = float(np.sum(values))
        except (ValueError, TypeError, AttributeError, ZeroDivisionError) as error:
            print(f"Policy protection: cannot evaluate a perfect episode for group {item.name} ({error}); "
                  "it is not protected under the return metric.", flush=True)
            result[item.name] = None
    return result

__all__ = ["upright_returns", "ActorAnchorConfig", "PolicyProtectionConfig", "ProtectedReplayConfig", "ProtectionCheckpointConfig",
           "ProtectionEvaluationConfig", "ProtectionPromotionConfig", "ProtectionRegressionConfig",
           "ProtectionScenario", "ScenarioSpec", "SEED_LIMIT", "build_suite", "confirmation_base",
           "confirmation_suite", "confirmation_total", "suite_fingerprint", "suite_total"]
