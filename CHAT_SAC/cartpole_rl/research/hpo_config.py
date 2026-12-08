"""Strict, editable budgets and search spaces for sequential learner tuning.

Search settings are deliberately separate from a learner's YAML. The training
task and fixed benchmark are frozen for the whole study; only named optimizer
or collection settings may vary between candidates.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
import math
from pathlib import Path
from typing import Mapping

from .algorithm_configs import ARCHITECTURE_FIELDS
from .config_io import parse_config_text


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


@dataclass(frozen=True)
class SearchParameter:
    kind: str = "float"
    low: float | int | None = None
    high: float | int | None = None
    log: bool = False
    step: float | int | None = None
    choices: tuple = ()

    def __post_init__(self):
        if not isinstance(self.choices, (list, tuple)):
            raise ValueError("Search choices must be a list")
        object.__setattr__(self, "choices", tuple(self.choices))
        if self.kind not in ("float", "int", "categorical"):
            raise ValueError("Search parameter kind must be float, int or categorical")
        if not isinstance(self.log, bool):
            raise ValueError("Search log must be true or false")
        if self.kind == "categorical":
            if not self.choices or self.low is not None or self.high is not None or self.step is not None or self.log:
                raise ValueError("Categorical search requires choices and no bounds, step or log")
            for value in self.choices:
                if value is not None and not isinstance(value, (str, bool, int, float)):
                    raise ValueError("Categorical choices must be scalar values")
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError("Categorical choices must be finite")
            if len({(type(v), v) for v in self.choices}) != len(self.choices):
                raise ValueError("Categorical choices must be distinct")
        else:
            _finite(self.low, "Search lower bound")
            _finite(self.high, "Search upper bound")
            if self.low > self.high or self.choices:
                raise ValueError("Search requires low <= high and no categorical choices")
            if self.log and (self.low <= 0 or self.step is not None):
                raise ValueError("Log search requires positive bounds and no step")
            if self.step is not None:
                _finite(self.step, "Search step")
                if self.step <= 0:
                    raise ValueError("Search step must be positive")
                quotient = (self.high - self.low) / self.step
                if not math.isclose(quotient, round(quotient), abs_tol=1e-8):
                    raise ValueError("Search bounds must be aligned with step")
            if self.kind == "int":
                for value in (self.low, self.high, 1 if self.step is None else self.step):
                    if isinstance(value, bool) or not isinstance(value, int):
                        raise ValueError("Integer search bounds and step must be integers")

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, Mapping):
            raise ValueError("Each search parameter must be a mapping")
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown search parameter settings: {sorted(unknown)}")
        return cls(**dict(values))

    def suggest(self, trial, name):
        if self.kind == "categorical":
            return trial.suggest_categorical(name, list(self.choices))
        kwargs = {"log": self.log}
        if self.step is not None:
            kwargs["step"] = self.step
        method = trial.suggest_int if self.kind == "int" else trial.suggest_float
        return method(name, self.low, self.high, **kwargs)

    def boundary_values(self):
        return self.choices if self.kind == "categorical" else (self.low, self.high)

    def to_dict(self):
        if self.kind == "categorical":
            return {"kind": self.kind, "choices": list(self.choices)}
        return {"kind": self.kind, "low": self.low, "high": self.high, "log": self.log,
                **({"step": self.step} if self.step is not None else {})}


def _default_space():
    return {
        "optimizer.actor_learning_rate": SearchParameter(low=1e-5, high=1e-3, log=True),
        "optimizer.critic_learning_rate": SearchParameter(low=1e-5, high=1e-3, log=True),
        "optimizer.alpha_learning_rate": SearchParameter(low=1e-5, high=1e-3, log=True),
        "optimizer.tau": SearchParameter(low=0.002, high=0.02, log=True),
        "optimizer.batch_size": SearchParameter(kind="categorical", choices=(256, 512, 1024)),
        "training.updates_per_batch": SearchParameter(kind="categorical", choices=(8, 16, 32)),
    }


@dataclass(frozen=True)
class HPOConfig:
    schema_version: int = 1
    study_name: str = "ps600_sac_tpe"
    max_trials: int = 12
    sampler_seed: int = 42
    startup_trials: int = 6
    include_baseline: bool = True
    resource_steps: tuple[int, ...] = (1_000_000, 3_000_000, 10_000_000)
    training_seeds: tuple[int, ...] = (7, 10007, 20007)
    tuning_seeds: tuple[int, ...] = tuple(range(3_000_000, 3_000_020))
    confirmation_training_seeds: tuple[int, ...] = (40007,)
    confirmation_seeds: tuple[int, ...] = tuple(range(4_000_000, 4_000_020))
    pruner: str = "median"
    prune_startup_trials: int = 4
    prune_warmup_rungs: int = 1
    prune_min_trials: int = 3
    evaluation_device: str = "cpu"
    confirmation_record_episodes: int = 2
    space: Mapping[str, SearchParameter] = field(default_factory=_default_space)

    def __post_init__(self):
        if self.schema_version != 1:
            raise ValueError("Unsupported HPO schema_version")
        if not isinstance(self.study_name, str) or not self.study_name.strip():
            raise ValueError("HPO study_name must be nonempty text")
        if not isinstance(self.include_baseline, bool):
            raise ValueError("include_baseline must be true or false")
        for name in ("max_trials", "startup_trials", "prune_min_trials"):
            _integer(getattr(self, name), name, 1)
        for name in ("sampler_seed", "prune_startup_trials", "prune_warmup_rungs", "confirmation_record_episodes"):
            _integer(getattr(self, name), name)
        for name in ("resource_steps", "training_seeds", "tuning_seeds", "confirmation_training_seeds", "confirmation_seeds"):
            sequence = getattr(self, name)
            if not isinstance(sequence, (tuple, list)):
                raise ValueError(f"{name} must be a list")
            if not sequence and name != "confirmation_training_seeds":
                raise ValueError(f"{name} must not be empty")
            for value in sequence:
                _integer(value, name, 1 if name == "resource_steps" else 0)
                if value >= 2**63 - 1:
                    raise ValueError(f"{name} exceeds supported signed 64-bit range")
            if len(set(sequence)) != len(sequence):
                raise ValueError(f"{name} values must be distinct")
            object.__setattr__(self, name, tuple(sequence))
        if tuple(sorted(self.resource_steps)) != self.resource_steps:
            raise ValueError("resource_steps must be strictly increasing cumulative budgets")
        if set(self.tuning_seeds) & set(self.confirmation_seeds):
            raise ValueError("Confirmation seeds must be held out from tuning seeds")
        if set(self.training_seeds) & set(self.confirmation_training_seeds):
            raise ValueError("Confirmation training seeds must differ from tuning training seeds")
        if self.pruner not in ("median", "none"):
            raise ValueError("pruner must be median or none; this sequential implementation has no population worker pool")
        if self.evaluation_device not in ("cpu", "cuda", "auto") and not self.evaluation_device.startswith("cuda:"):
            raise ValueError("evaluation_device must be cpu, cuda[:index], or auto")
        if not isinstance(self.space, Mapping) or not self.space:
            raise ValueError("HPO space must be a nonempty mapping")
        parsed = {}
        for key, value in self.space.items():
            if not isinstance(key, str) or key.count(".") != 1:
                raise ValueError("Search paths must be optimizer.<field> or training.<field>")
            parsed[key] = value if isinstance(value, SearchParameter) else SearchParameter.from_dict(value)
        if "optimizer.gamma" in parsed and "optimizer.discount_horizon_seconds" in parsed:
            raise ValueError("Search gamma or discount_horizon_seconds, not both")
        from .learning_schedule import FrozenMapping
        object.__setattr__(self, "space", FrozenMapping(parsed))

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, Mapping):
            raise ValueError("HPO settings must be a mapping")
        unknown = set(values) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown HPO settings: {sorted(unknown)}")
        return cls(**dict(values))

    def to_dict(self):
        result = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "space"}
        result = {key: list(value) if isinstance(value, tuple) else value for key, value in result.items()}
        result["space"] = {key: value.to_dict() for key, value in self.space.items()}
        return result

    def rounded_resources(self, config):
        # One vector tick is indivisible; every candidate uses the same rounding.
        width = config.training.num_envs
        return tuple(((value + width - 1) // width) * width for value in self.resource_steps)

    def budget_preview(self, config):
        resources = self.rounded_resources(config)
        return {"trials": self.max_trials, "training_seeds": len(self.training_seeds),
                "resource_steps_per_seed": list(resources),
                "maximum_search_transitions": self.max_trials * len(self.training_seeds) * resources[-1],
                "maximum_confirmation_transitions": len(self.confirmation_training_seeds) * resources[-1],
                "maximum_tuning_episodes": self.max_trials * len(self.training_seeds) * len(resources) * len(self.tuning_seeds),
                "confirmation_episodes": (len(self.confirmation_training_seeds) or len(self.training_seeds)) * len(self.confirmation_seeds),
                "concurrent_learners": 1, "pruning_can_reduce_budget": self.pruner != "none"}

    def validate_for(self, config):
        config.validate()
        resources = self.rounded_resources(config)
        if len(set(resources)) != len(resources):
            raise ValueError("HPO resource rungs collapse to the same vector tick; increase their spacing")
        if not config.on_policy and resources[0] <= config.training.learning_starts:
            raise ValueError("First HPO resource must exceed learning_starts")
        for name, spec in self.space.items():
            for value in spec.boundary_values():
                apply_parameters(config, {name: value})
                if name == "training.learning_starts" and not config.on_policy and value >= resources[0]:
                    raise ValueError("All searched learning_starts values must be below the first resource")
        training_blocks = [range(seed, seed + config.training.num_envs)
                           for seed in self.training_seeds + self.confirmation_training_seeds]
        for index, block in enumerate(training_blocks):
            if block.stop >= 2**63 - 1:
                raise ValueError("Training seed block exceeds signed 64-bit range")
            if any(max(block.start, other.start) < min(block.stop, other.stop)
                   for other in training_blocks[:index]):
                raise ValueError("Training and confirmation seed blocks must not overlap after num_envs expansion")
        held_out = set(self.tuning_seeds + self.confirmation_seeds)
        if any(any(seed in block for seed in held_out) for block in training_blocks):
            raise ValueError("Held-out evaluation seeds overlap training environment seeds")
        schedule = config.learning_schedule
        if schedule.enabled and getattr(schedule, "mode", "stages") == "adaptive":
            used = {s for group in schedule.adaptive.evaluation.seed_sets().values() for s in group}
            if held_out & used:
                raise ValueError("HPO held-out seeds overlap adaptive training or benchmark validation seeds")
        else:
            intervals = [config.training.snapshot_every]
            episodes = config.evaluation.episodes
            if schedule.enabled:
                intervals += [stage.gate.eval_every for stage in config.resolved_stages]
                episodes = max([episodes] + [stage.gate.validation_episodes for stage in config.resolved_stages])
            elif config.gate_config.enabled:
                intervals.append(config.gate_config.eval_every)
            # Conservative upper bound: include a final candidate at each rung
            # and allocator skips across every possible training seed block.
            batches = resources[-1] // min(intervals) + len(resources) + 2
            stop = config.evaluation.seed + batches * episodes + sum(len(block) for block in training_blocks)
            if any(config.evaluation.seed <= seed < stop for seed in held_out):
                raise ValueError("HPO held-out seeds overlap possible learner validation seeds")
        if self.include_baseline:
            self.baseline_parameters(config)
        return self

    def baseline_parameters(self, config):
        values = {}
        for path, spec in self.space.items():
            section, name = path.split(".", 1)
            if name == "discount_horizon_seconds" and section == "optimizer":
                gamma = config.algorithm_config.gamma
                if not 0 < gamma < 1:
                    raise ValueError("Baseline gamma has no finite discount horizon; disable include_baseline or change gamma")
                value = -config.simulator.control_dt / math.log(gamma)
            else:
                owner = config.algorithm_config if section == "optimizer" else config.training
                value = getattr(owner, name)
                if value is None and name.endswith("learning_rate"):
                    value = config.algorithm_config.learning_rate
            if spec.kind == "categorical":
                fits = any(type(value) is type(choice) and value == choice for choice in spec.choices)
            else:
                fits = isinstance(value, (int, float)) and not isinstance(value, bool) and spec.low <= value <= spec.high
                if fits and spec.step is not None:
                    ratio = (value - spec.low) / spec.step
                    fits = math.isclose(ratio, round(ratio), abs_tol=1e-8)
            if not fits:
                raise ValueError(f"Baseline {path}={value!r} is outside the search space; include it or set include_baseline: false")
            values[path] = value
        return values


def apply_parameters(config, parameters):
    """Only alter the selected learner, preserving task, seed and resource budget."""
    optimizer = config.algorithm_config
    opt, training = {}, {}
    allowed_training = {"updates_per_batch", "rollout_steps", "learning_starts", "random_action_hold_steps"}
    for path, value in parameters.items():
        section, name = path.split(".", 1)
        if section == "optimizer":
            if name == "discount_horizon_seconds":
                _finite(value, path)
                if value <= 0:
                    raise ValueError("discount_horizon_seconds must be positive")
                opt["gamma"] = math.exp(-config.simulator.control_dt / value)
            elif name not in {f.name for f in fields(optimizer)} or name in (*ARCHITECTURE_FIELDS, "replay_device"):
                # Each candidate continuation keeps one architecture; comparing
                # topologies needs separate runs/studies, not scalar search.
                raise ValueError(f"Unsupported optimizer search field for {config.algorithm}: {name}")
            else:
                opt[name] = value
        elif section == "training" and name in allowed_training:
            training[name] = value
        else:
            raise ValueError(f"HPO cannot change task, algorithm, devices or resources: {path}")
    if "learning_rate" in opt:
        # A generic LR search must not be silently shadowed by an inherited
        # actor/critic/temperature override; separately searched overrides win.
        for name in ("actor_learning_rate", "critic_learning_rate", "alpha_learning_rate"):
            if hasattr(optimizer, name):
                opt.setdefault(name, None)
    return replace(config, **{config.algorithm: replace(optimizer, **opt)},
                   training=replace(config.training, **training)).validate()


def load_hpo_config(path):
    path = Path(path)
    return HPOConfig.from_dict(parse_config_text(path.read_text(encoding="utf-8"),
        format="json" if path.suffix.lower() == ".json" else "yaml"))


__all__ = ["HPOConfig", "SearchParameter", "apply_parameters", "load_hpo_config"]
