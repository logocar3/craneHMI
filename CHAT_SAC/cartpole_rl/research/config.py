"""Validated, serializable research settings with an immutable physical target."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from functools import cached_property
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from ..curriculum import CurriculumConfig
from ..physics import SimulatorConfig
from ..simulators.model_file import SimulatorSource, resolve_simulator_section
from ..simulators.registry import backend_for, simulator_to_dict
from .rewards import DEFAULT_REWARD_HISTORY_STEPS, RewardConfig, validate_reward
from .staged_curriculum import StagedCurriculumConfig
from .learning_schedule import LearningScheduleConfig
from .config_io import parse_config_text
from .algorithm_configs import (
    ALGORITHM_NAMES, SACConfig, PPOConfig, TD3Config, TQCConfig, D3POConfig, ALGORITHM_CONFIG_TYPES,
    ON_POLICY_ALGORITHMS,
)
from .multiobjective_config import MultiobjectiveConfig
from .restart_config import StateRestartConfig, history_steps, required_remaining_steps
from .protection_config import PolicyProtectionConfig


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


def _construct(cls, values):
    if not isinstance(values, Mapping):
        raise ValueError(f"{cls.__name__} settings must be a mapping")
    unknown = set(values) - {item.name for item in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} settings: {sorted(unknown)}")
    if cls is RewardConfig:
        return RewardConfig.from_dict(values)   # objectives alone imply their sum as the scalar
    return cls(**dict(values))


TASKS = ("swingup", "tracking")
# Reference-tracking settings; ignored (and omitted when saved at their defaults) for swing-up.
TRACKING_FIELDS = ("reference_range", "reference_min_step", "reference_position_tolerance",
                   "reference_velocity_tolerance", "reference_angle_tolerance_deg",
                   "reference_angular_velocity_tolerance", "reference_hold_seconds", "reference_success_targets",
                   "reference_end_on_reach", "reference_start_range")
TASK_FIELDS = ("task",) + TRACKING_FIELDS + ("reward_inputs", "start_sway_input")
MAX_REWARD_INPUTS = 8  # reward variables input1..input8
TRACKING_OBSERVATION_DIM = 2  # reference/position_limit, (measured x - reference)/position_limit


def drop_default_task_fields(environment: dict) -> dict:
    """Remove task settings equal to their defaults so swing-up configuration identities stay unchanged."""
    defaults = EnvironmentConfig()
    for name in TASK_FIELDS:
        if name in environment and environment[name] == getattr(defaults, name):
            environment.pop(name)
    if environment.get("reward_inputs") is not None:
        environment["reward_inputs"] = [list(pair) for pair in environment["reward_inputs"]]
    return environment


@dataclass(frozen=True)
class EnvironmentConfig:
    history_length: int = 16
    history_stride: int = 10
    recent_action_steps: int = 3
    episode_seconds: float = 12.0
    success_angle_deg: float = 10.0
    success_cart_position: float | None = None
    success_hold_seconds: float = 2.0
    operating_clearance: float = 0.0
    reward_history_steps: int = DEFAULT_REWARD_HISTORY_STEPS
    include_time: bool = False
    # Task: "swingup" (default) or "tracking": the pole starts hanging, the cart must reach random
    # position references with as little pole swing as possible; a reached reference is replaced.
    task: str = "swingup"
    reference_range: float | None = None             # references are uniform in +/- this (m); None = 0.6 x operating limit
    reference_min_step: float = 0.05                 # a new reference is at least this far from the cart (m)
    reference_position_tolerance: float = 0.02       # |x - reference| (m)
    reference_velocity_tolerance: float = 0.05       # |cart speed| (m/s)
    reference_angle_tolerance_deg: float = 5.0       # pole angle from hanging (deg)
    reference_angular_velocity_tolerance: float = 0.4  # |pole angular rate| (rad/s)
    reference_hold_seconds: float = 0.5              # all tolerances met this long -> reached, new reference
    reference_success_targets: int = 3               # an episode succeeds after reaching this many references
    reference_end_on_reach: bool = False             # reaching the reference ends the episode (one move each)
    reference_start_range: float | None = None       # start the cart uniformly in +/- this (m); None = +/-5 cm
    # Per-episode inputs the policy observes and the reward uses (input1, input2, ...): [low, high] each.
    reward_inputs: tuple | None = None
    # Reward input (1-based) that is a per-episode pole sway limit in degrees: each episode then starts
    # with the pole within +-half that limit of hanging. None: the default +-0.05 rad start.
    start_sway_input: int | None = None

    def __post_init__(self):
        if self.reward_inputs is not None and not isinstance(self.reward_inputs, tuple):
            # YAML/JSON lists -> immutable tuples, so configurations compare and hash by value.
            try:
                object.__setattr__(self, "reward_inputs", tuple(tuple(pair) for pair in self.reward_inputs))
            except TypeError as error:
                raise ValueError("environment.reward_inputs must be a list of [low, high] pairs") from error

    @property
    def reward_input_count(self):
        return 0 if self.reward_inputs is None else len(self.reward_inputs)

    def validate(self, simulator):
        if self.reward_inputs is not None:
            if not 1 <= len(self.reward_inputs) <= MAX_REWARD_INPUTS:
                raise ValueError(f"environment.reward_inputs needs 1 to {MAX_REWARD_INPUTS} [low, high] pairs, or null")
            for index, pair in enumerate(self.reward_inputs, 1):
                if len(pair) != 2:
                    raise ValueError(f"environment.reward_inputs[{index}] (input{index}) must be [low, high]")
                _finite(pair[0], f"environment.reward_inputs input{index} low")
                _finite(pair[1], f"environment.reward_inputs input{index} high")
                if pair[0] > pair[1]:
                    raise ValueError(f"environment.reward_inputs input{index}: low must not exceed high")
        if self.start_sway_input is not None:
            _integer(self.start_sway_input, "environment.start_sway_input")
            if self.start_sway_input > self.reward_input_count:
                raise ValueError("environment.start_sway_input must name a configured reward input "
                                 f"(1 to {self.reward_input_count})")
            if self.reward_inputs[self.start_sway_input - 1][0] <= 0:
                raise ValueError(f"environment.start_sway_input: input{self.start_sway_input} is a sway limit in "
                                 "degrees, so its range must be positive")
        _integer(self.history_length, "history_length", 2)
        _integer(self.history_stride, "history_stride")
        _integer(self.recent_action_steps, "recent_action_steps", 0)
        _integer(self.reward_history_steps, "reward_history_steps", 0)
        if not isinstance(self.include_time, bool):
            raise ValueError("include_time must be boolean")
        delay = simulator.input_delay_range[1] if simulator.input_delay_range else simulator.input_delay_samples
        if self.history_stride > 1 and self.recent_action_steps < delay:
            raise ValueError("recent_action_steps must cover the maximum configured input delay")
        if self.history_stride == 1 and max(self.history_length, self.recent_action_steps) < delay:
            raise ValueError("Action history must cover the maximum configured input delay")
        _finite(self.episode_seconds, "episode_seconds", 0, strict_min=True)
        steps = self.episode_seconds / simulator.control_dt
        if not math.isclose(steps, round(steps), abs_tol=1e-7, rel_tol=0):
            raise ValueError("episode_seconds must be a multiple of control_dt")
        _finite(self.success_angle_deg, "success_angle_deg", 0, 179.999, True)
        _finite(self.success_hold_seconds, "success_hold_seconds", 0, strict_min=True)
        _finite(self.operating_clearance, "operating_clearance", 0)
        if self.operating_limit(simulator) <= 0:
            raise ValueError("operating_clearance must be less than position_limit")
        if self.success_cart_position is not None:
            _finite(self.success_cart_position, "success_cart_position", 0,
                    self.operating_limit(simulator), True)
        if self.position_tolerance(simulator) > self.operating_limit(simulator):
            raise ValueError("success_cart_position must fit within the operating position limit")
        if self.task not in TASKS:
            raise ValueError(f"environment.task must be one of {', '.join(TASKS)}")
        if self.task == "tracking":
            for name in ("reference_position_tolerance", "reference_velocity_tolerance",
                         "reference_angle_tolerance_deg", "reference_angular_velocity_tolerance",
                         "reference_hold_seconds"):
                _finite(getattr(self, name), f"environment.{name}", 0, strict_min=True)
            _finite(self.reference_min_step, "environment.reference_min_step", 0)
            _integer(self.reference_success_targets, "environment.reference_success_targets", 1)
            if not isinstance(self.reference_end_on_reach, bool):
                raise ValueError("environment.reference_end_on_reach must be true or false")
            if self.reference_start_range is not None:
                _finite(self.reference_start_range, "environment.reference_start_range", 0)
                if self.reference_start_range + 0.01 >= self.operating_limit(simulator):
                    raise ValueError("environment.reference_start_range must stay at least 1 cm inside the "
                                     "operating limit (position_limit - operating_clearance)")
            if self.reference_end_on_reach and self.reference_success_targets != 1:
                raise ValueError("environment.reference_success_targets must be 1 when reference_end_on_reach is "
                                 "true: the episode ends at the first reached reference")
            if self.reference_range is not None:
                _finite(self.reference_range, "environment.reference_range", 0, strict_min=True)
            reference = self.tracking_range(simulator)
            if reference + self.reference_position_tolerance >= self.operating_limit(simulator):
                raise ValueError("environment.reference_range plus reference_position_tolerance must stay inside "
                                 "the operating limit (position_limit - operating_clearance)")
            if self.reference_min_step >= reference:
                raise ValueError("environment.reference_min_step must be smaller than reference_range")
            if self.reference_hold_seconds > self.episode_seconds:
                raise ValueError("environment.reference_hold_seconds must not exceed episode_seconds")

    def tracking_range(self, simulator):
        return (0.6 * self.operating_limit(simulator) if self.reference_range is None
                else float(self.reference_range))
    @property
    def observation_dim(self):
        return (self.history_length * 4 + self.recent_action_steps + int(self.include_time)
                + (TRACKING_OBSERVATION_DIM if self.task == "tracking" else 0) + self.reward_input_count)

    def position_tolerance(self, simulator):
        return (min(0.50, simulator.position_limit * 0.50 / 2.4)
                if self.success_cart_position is None else self.success_cart_position)

    def operating_limit(self, simulator):
        return simulator.position_limit - self.operating_clearance


@dataclass(frozen=True)
class TrainingConfig:
    total_transitions: int = 3000000
    num_envs: int = 1024
    rollout_steps: int = 8
    updates_per_batch: int = 32
    learning_starts: int = 50000
    random_action_hold_steps: int = 1
    seed: int = 7
    device: str = "cuda"
    dtype: str = "float32"
    snapshot_every: int = 50000
    checkpoint_every: int = 500000
    log_every_seconds: float = 2.0
    save_replay: bool = False
    best_checkpoint_include_replay: bool = True
    torch_threads: int = 1
    # Full learner files kept for superseded best pairs, besides every pair an
    # alias still names. 0 keeps the complete history (unbounded disk use).
    keep_best_training_checkpoints: int = 3
    # Replay each SAC update as a recorded CUDA graph (CUDA learners only).
    # Execution only: the update computes the same objective either way.
    cuda_graph_updates: bool = True
    # Device of the SAC learner (networks, optimizers, replay). None: same as
    # ``device``, which then also runs the simulator. Typical split for small
    # batches of environments: device=cpu (simulator), learner_device=cuda.
    learner_device: str | None = None

    def validate(self):
        for name in ("total_transitions", "num_envs", "rollout_steps", "updates_per_batch",
                     "snapshot_every", "checkpoint_every", "torch_threads", "random_action_hold_steps"):
            _integer(getattr(self, name), name)
        _integer(self.learning_starts, "learning_starts", 0)
        _integer(self.keep_best_training_checkpoints, "keep_best_training_checkpoints", 0)
        _integer(self.seed, "seed", 0)
        _finite(self.log_every_seconds, "log_every_seconds", 0, strict_min=True)
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be float32 or float64")
        if self.device not in ("cpu", "cuda", "auto") and not self.device.startswith("cuda:"):
            raise ValueError("device must be cpu, cuda[:index], or auto")
        if not isinstance(self.save_replay, bool):
            raise ValueError("save_replay must be boolean")
        if not isinstance(self.best_checkpoint_include_replay, bool):
            raise ValueError("best_checkpoint_include_replay must be boolean")
        if not isinstance(self.cuda_graph_updates, bool):
            raise ValueError("cuda_graph_updates must be boolean")
        if self.learner_device is not None and (
                not isinstance(self.learner_device, str) or (
                    self.learner_device not in ("cpu", "cuda", "auto")
                    and not self.learner_device.startswith("cuda:"))):
            raise ValueError("learner_device must be null, cpu, cuda[:index], or auto")


@dataclass(frozen=True)
class EvaluationConfig:
    episodes: int = 20
    seed: int = 1000000
    device: str = "cpu"
    record_episodes: int = 4
    poll_seconds: float = 2.0
    auto_start: bool = True
    final_wait_seconds: float = 120.0

    def validate(self):
        _integer(self.episodes, "evaluation episodes")
        _integer(self.seed, "evaluation seed", 0)
        _integer(self.record_episodes, "record_episodes", 0)
        _finite(self.poll_seconds, "poll_seconds", 0, strict_min=True)
        _finite(self.final_wait_seconds, "final_wait_seconds", 0)
        if self.device not in ("cpu", "cuda", "auto") and not self.device.startswith("cuda:"):
            raise ValueError("evaluation device must be cpu, cuda[:index], or auto")
        if not isinstance(self.auto_start, bool):
            raise ValueError("auto_start must be boolean")


@dataclass(frozen=True)
class LoggingConfig:
    tensorboard: bool = True
    mlflow: bool = False
    mlflow_uri: str | None = None
    experiment: str = "PS600"

    def validate(self):
        if not isinstance(self.tensorboard, bool) or not isinstance(self.mlflow, bool):
            raise ValueError("Logging toggles must be booleans")
        if not isinstance(self.experiment, str) or not self.experiment.strip():
            raise ValueError("experiment must be a nonempty string")


@dataclass(frozen=True)
class ResearchConfig:
    simulator: SimulatorConfig = field(default_factory=SimulatorConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    sac: SACConfig = field(default_factory=SACConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    curriculum: CurriculumConfig = field(default_factory=lambda: CurriculumConfig(enabled=True))
    staged_curriculum: StagedCurriculumConfig = field(default_factory=StagedCurriculumConfig)
    learning_schedule: LearningScheduleConfig = field(default_factory=LearningScheduleConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    schema_version: int = 1
    algorithm: str = "sac"
    ppo: PPOConfig = field(default_factory=PPOConfig)
    td3: TD3Config = field(default_factory=TD3Config)
    tqc: TQCConfig = field(default_factory=TQCConfig)
    sac_lexicographic: SACConfig = field(default_factory=SACConfig)
    d3po: D3POConfig = field(default_factory=D3POConfig)
    multiobjective: MultiobjectiveConfig = field(default_factory=MultiobjectiveConfig)
    state_restarts: StateRestartConfig = field(default_factory=StateRestartConfig)
    policy_protection: PolicyProtectionConfig = field(default_factory=PolicyProtectionConfig)
    # Where ``simulator`` came from when it was loaded from a plant model file
    # (provenance only: ``simulator`` always holds the complete parameters).
    simulator_source: SimulatorSource | None = None

    def __post_init__(self):
        # Runtime reward revisions are active state. Freeze the original
        # inherited expression visibly in schedule.defaults before they change.
        object.__setattr__(self, "learning_schedule", self.learning_schedule.bind_defaults(self))

    @cached_property
    def resolved_stages(self):
        return tuple(self.learning_schedule.resolve(self, index)
                     for index in range(self.learning_schedule.stage_count))

    @property
    def adaptive_curriculum(self):
        return self.learning_schedule.is_adaptive

    @property
    def observation_dim(self):
        return self.environment.observation_dim

    @property
    def algorithm_config(self):
        return getattr(self, self.algorithm)

    @property
    def on_policy(self):
        return self.algorithm in ON_POLICY_ALGORITHMS

    @property
    def vector_reward(self):
        """The learner trains on reward.objectives (one return per objective)."""
        return self.algorithm == "d3po"

    @property
    def constrained_multiobjective(self):
        return self.algorithm == "sac_lexicographic"

    @property
    def gate_config(self):
        return self.gate_for(0)

    def gate_for(self, stage_index=0):
        if self.learning_schedule.enabled:
            from .schedule_state import ScheduleGateView
            return ScheduleGateView(self, stage_index)
        return self.staged_curriculum if self.staged_curriculum.enabled else self.curriculum

    def effective_environment(self, environment):
        """Use one authoritative goal definition before validation or execution."""
        if self.constrained_multiobjective:
            return replace(environment, success_angle_deg=self.multiobjective.angle_limit_deg,
                           success_cart_position=self.multiobjective.position_limit,
                           success_hold_seconds=self.multiobjective.window_seconds)
        return environment

    def validate(self):
        if self.schema_version != 1:
            raise ValueError("Unsupported research config schema_version")
        if not self.learning_schedule.enabled:
            self.effective_environment(self.environment).validate(self.simulator)
        if self.algorithm not in ALGORITHM_NAMES:
            raise ValueError(f"algorithm must be one of {', '.join(ALGORITHM_NAMES)}")
        self.algorithm_config.validate()
        self.training.validate()
        self.evaluation.validate()
        self.logging.validate()
        if sum((self.learning_schedule.enabled, self.staged_curriculum.enabled, self.curriculum.enabled)) > 1:
            raise ValueError("Enable only one of learning_schedule, staged_curriculum or curriculum")
        backend = backend_for(self.simulator)
        backend.check_config(self.simulator)
        if (self.curriculum.enabled or self.staged_curriculum.enabled) and not backend.supports_friction_scale:
            raise ValueError(f"The {backend.name} simulator does not support friction scaling; "
                             "disable curriculum/staged_curriculum or use a learning_schedule")
        if self.learning_schedule.enabled:
            self.reward.validate()
            self.learning_schedule.validate(self)
        else:
            validate_reward(self.reward, self.simulator,
                            history_steps=self.environment.reward_history_steps,
                            maximum_steps=int(round(self.environment.episode_seconds / self.simulator.control_dt)))
        gate = self.gate_config
        if not self.learning_schedule.enabled:
            gate.validate_episode(self.environment.episode_seconds)
        if not self.learning_schedule.enabled and gate.enabled and self.effective_environment(self.environment).success_hold_seconds > self.environment.episode_seconds:
            raise ValueError("A curriculum episode cannot be shorter than its success hold")
        if not self.learning_schedule.enabled and gate.enabled and self.evaluation.episodes != gate.validation_episodes:
            raise ValueError("evaluation.episodes must match the active curriculum's validation_episodes")
        if self.staged_curriculum.enabled:
            staged = self.staged_curriculum
            staged.validate_target(self.simulator, self.environment.operating_clearance)
            # Validate the action history against all stages, including delays
            # not yet active in the initial frictionless environment.
            maximum_delay = max(pair[1] for pair in staged.delay_ranges)
            self.effective_environment(self.environment).validate(replace(self.simulator,
                input_delay_samples=maximum_delay, input_delay_range=None))
            for index in (0, len(staged.stages()) - 1):
                validate_reward(staged.reward_for_stage(index, self.simulator,
                    self.environment.operating_clearance), self.simulator,
                    history_steps=self.environment.reward_history_steps,
                    maximum_steps=int(round(self.environment.episode_seconds / self.simulator.control_dt)))
        if self.constrained_multiobjective:
            if not self.environment.include_time:
                raise ValueError("sac_lexicographic requires environment.include_time: true for its finite horizon")
            from .domain_randomization import parameter_bounds
            profiles = ([(stage.simulator, stage.environment, stage.to_dict()["randomization"])
                         for stage in self.resolved_stages] if self.learning_schedule.enabled else
                        [(self.simulator, self.environment, {})])
            for simulator, environment, randomization in profiles:
                limit = parameter_bounds(simulator, randomization, "position_limit")[0]
                self.multiobjective.validate(episode_seconds=environment.episode_seconds,
                    control_dt=simulator.control_dt,
                    physical_position_limit=limit - environment.operating_clearance)
                replace(environment, success_angle_deg=self.multiobjective.angle_limit_deg,
                        success_cart_position=self.multiobjective.position_limit,
                        success_hold_seconds=self.multiobjective.window_seconds).validate(simulator)
        if self.vector_reward:
            self._validate_vector_reward()
        self.state_restarts.validate()
        if self.state_restarts.enabled:
            self._validate_state_restarts()
        self.policy_protection.validate_for(self)
        # Fail before training rather than evaluating on training reset seeds.
        train_seeds = range(self.training.seed, self.training.seed + self.training.num_envs)
        evaluation_count = (max(stage.gate.validation_episodes for stage in self.resolved_stages)
                            if self.learning_schedule.enabled else self.evaluation.episodes)
        eval_seeds = range(self.evaluation.seed, self.evaluation.seed + evaluation_count)
        if max(train_seeds.start, eval_seeds.start) < min(train_seeds.stop, eval_seeds.stop):
            raise ValueError("Training and evaluation reset seeds must be disjoint")
        if self.adaptive_curriculum:
            if self.constrained_multiobjective and self.multiobjective.rollback_on_failure:
                raise ValueError("Adaptive curricula keep current actor weights; set multiobjective.rollback_on_failure: false")
            for kind, seeds in self.learning_schedule.adaptive.evaluation.seed_sets().items():
                if any(seed in train_seeds for seed in seeds):
                    raise ValueError(f"Adaptive {kind} seeds must be disjoint from training reset seeds")
        return self

    def _validate_vector_reward(self):
        rewards = ([stage.reward for stage in self.resolved_stages] if self.learning_schedule.enabled
                   else [self.reward])
        names = self.reward.objective_names
        if len(names) < 2:
            raise ValueError("d3po needs a vector reward: define at least two reward.objectives "
                             "(the reward canvas: draw a region around each objective's blocks)")
        for index, reward in enumerate(rewards):
            if len(reward.objectives) != len(names):
                raise ValueError(f"d3po: stage {index + 1} reward has {len(reward.objectives)} objectives; "
                                 f"every reward of the run needs the same {len(names)} (the value network has one head each)")
        self.d3po.preference_for(len(names))
        self.d3po.check_floor(len(names))

    def restart_profiles(self):
        """Every effective (simulator, environment, randomization) a learner can run."""
        if self.learning_schedule.enabled:
            return [(stage.simulator, self.effective_environment(stage.environment),
                     stage.to_dict()["randomization"]) for stage in self.resolved_stages]
        return [(self.simulator, self.effective_environment(self.environment), {})]

    def _validate_state_restarts(self):
        from .domain_randomization import parameter_bounds
        settings = self.state_restarts
        for simulator, environment, randomization in self.restart_profiles():
            dt = simulator.control_dt
            horizon = int(round(environment.episode_seconds / dt))
            needed = history_steps(history_length=environment.history_length,
                                   history_stride=environment.history_stride,
                                   reward_history_steps=environment.reward_history_steps)
            remaining = required_remaining_steps(settings, success_hold_seconds=environment.success_hold_seconds,
                                                 control_dt=dt)
            if needed > horizon - remaining:
                raise ValueError(
                    "state_restarts cannot capture any state: genuine history needs "
                    f"{needed} steps but the horizon leaves only {horizon - remaining} after reserving "
                    f"{remaining} remaining steps (min_remaining_seconds / success window)")
            envelope = dict(randomization)
            if self.adaptive_curriculum:
                envelope.update(self.learning_schedule.adaptive.allowed_randomization())
            limit = parameter_bounds(simulator, envelope, "position_limit")[0]
            if limit - environment.operating_clearance - settings.extra_clearance <= 0:
                raise ValueError("state_restarts.extra_clearance leaves no interior region inside the operating boundary")

    def to_dict(self):
        result = asdict(self)
        result["simulator"] = simulator_to_dict(self.simulator)
        if self.simulator_source is None:
            result.pop("simulator_source")  # Absent provenance keeps historical identities.
        else:
            result["simulator_source"] = self.simulator_source.to_dict()
        result["reward"] = self.reward.to_dict()   # objectives only when present (keeps identities)
        result["curriculum"] = self.curriculum.to_dict()
        result["staged_curriculum"] = self.staged_curriculum.to_dict()
        result["learning_schedule"] = self.learning_schedule.to_dict()
        if self.environment.reward_history_steps == DEFAULT_REWARD_HISTORY_STEPS:
            # Keep legacy/default configuration identity stable.
            result["environment"].pop("reward_history_steps")
        if not self.environment.include_time:
            result["environment"].pop("include_time")
        drop_default_task_fields(result["environment"])
        if self.training.keep_best_training_checkpoints == TrainingConfig.keep_best_training_checkpoints:
            # Disk retention only: keep historical configuration identities.
            result["training"].pop("keep_best_training_checkpoints")
        if self.training.cuda_graph_updates == TrainingConfig.cuda_graph_updates:
            # Execution only: keep historical configuration identities.
            result["training"].pop("cuda_graph_updates")
        if self.training.learner_device is None:
            result["training"].pop("learner_device")
        if self.constrained_multiobjective or self.multiobjective != MultiobjectiveConfig():
            result["multiobjective"] = self.multiobjective.to_dict()
        else:
            result.pop("multiobjective")
        if self.learning_schedule == LearningScheduleConfig():
            # Preserve historical canonical configuration hashes when the new
            # feature is absent. Disabled authored schedules are still saved.
            result.pop("learning_schedule")
        for name, cls in ALGORITHM_CONFIG_TYPES.items():
            result[name]["hidden_sizes"] = list(getattr(self, name).hidden_sizes)
            for override in ("actor_hidden_sizes", "critic_hidden_sizes"):
                # Absent overrides are omitted so unchanged experiments keep
                # their historical canonical form and configuration hash.
                value = getattr(getattr(self, name), override)
                if value is None:
                    result[name].pop(override)
                else:
                    result[name][override] = list(value)
            if name != self.algorithm and getattr(self, name) == cls():
                result.pop(name)
        if self.state_restarts == StateRestartConfig():
            result.pop("state_restarts")  # Disabled default: keep historical identities.
        else:
            result["state_restarts"] = self.state_restarts.to_dict()
        if self.policy_protection == PolicyProtectionConfig():
            result.pop("policy_protection")  # Disabled default: keep historical identities.
        else:
            result["policy_protection"] = self.policy_protection.to_dict()
        if self.algorithm == "sac":
            result.pop("algorithm")  # Preserve existing SAC configuration identities.
        return result

    @classmethod
    def from_dict(cls, values: Mapping[str, Any], *, base_dir: str | Path | None = None):
        """``base_dir`` resolves a relative ``simulator.file`` (plant model file)."""
        if not isinstance(values, Mapping):
            raise ValueError("Research configuration must be a mapping")
        unknown = set(values) - {item.name for item in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown research configuration sections: {sorted(unknown)}")
        kwargs = dict(values)
        types = {"environment": EnvironmentConfig,
                 "sac": SACConfig, "ppo": PPOConfig, "td3": TD3Config, "tqc": TQCConfig,
                 "sac_lexicographic": SACConfig, "d3po": D3POConfig,
                 "training": TrainingConfig,
                 "evaluation": EvaluationConfig, "logging": LoggingConfig,
                 "reward": RewardConfig}
        if "simulator" in kwargs:
            kwargs["simulator"], source = resolve_simulator_section(kwargs["simulator"], base_dir=base_dir)
            if source is not None:
                kwargs["simulator_source"] = source
        if kwargs.get("simulator_source") is not None:
            kwargs["simulator_source"] = SimulatorSource.from_dict(kwargs["simulator_source"])
        for name, section in types.items():
            if name in kwargs:
                kwargs[name] = _construct(section, kwargs[name])
        if "multiobjective" in kwargs:
            kwargs["multiobjective"] = MultiobjectiveConfig.from_dict(kwargs["multiobjective"])
        if "state_restarts" in kwargs:
            kwargs["state_restarts"] = StateRestartConfig.from_dict(kwargs["state_restarts"])
        if "policy_protection" in kwargs:
            kwargs["policy_protection"] = PolicyProtectionConfig.from_dict(kwargs["policy_protection"])
        if "curriculum" in kwargs:
            kwargs["curriculum"] = CurriculumConfig.from_dict(kwargs["curriculum"])
        if "staged_curriculum" in kwargs:
            kwargs["staged_curriculum"] = StagedCurriculumConfig.from_dict(kwargs["staged_curriculum"])
        if "learning_schedule" in kwargs:
            kwargs["learning_schedule"] = LearningScheduleConfig.from_dict(kwargs["learning_schedule"])
            if kwargs["learning_schedule"].enabled and "curriculum" not in kwargs:
                kwargs["curriculum"] = CurriculumConfig(enabled=False)
        return cls(**kwargs).validate()


def load_config(path: str | Path) -> ResearchConfig:
    path = Path(path)
    return load_config_text(path.read_text(encoding="utf-8"),
                            format="json" if path.suffix.lower() == ".json" else "yaml",
                            base_dir=path.parent)


def load_config_text(text: str, *, format="yaml", base_dir: str | Path | None = None) -> ResearchConfig:
    """Use the same strict parser for files, GUI drafts and CLI validation."""
    return ResearchConfig.from_dict(parse_config_text(text, format=format), base_dir=base_dir)


def with_plant_model(config: ResearchConfig, path: str | Path, **overrides) -> ResearchConfig:
    """``config`` with its base simulator replaced by a plant model file.

    Stage overrides and randomization in the configuration still apply on top
    of the new plant; ``overrides`` change single plant parameters.
    """
    values = config.to_dict()
    values.pop("simulator_source", None)
    values["simulator"] = {"file": str(Path(path).expanduser().resolve()), **overrides}
    return ResearchConfig.from_dict(values)


def save_config(path: str | Path, config: ResearchConfig):
    from .atomic_io import write_json_atomic, write_text_atomic
    path = Path(path)
    config.validate()
    if path.suffix.lower() == ".json":
        write_json_atomic(path, config.to_dict())
    else:
        import yaml
        write_text_atomic(path, yaml.safe_dump(config.to_dict(), sort_keys=False))


def config_hash(config: ResearchConfig | Mapping[str, Any]):
    values = config.to_dict() if isinstance(config, ResearchConfig) else config
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def resolve_device(requested: str):
    import torch
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Install CUDA-enabled PyTorch and a compatible NVIDIA driver, or use --device cpu for a CPU check.")
    return device

