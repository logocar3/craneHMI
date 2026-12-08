"""Progress and independent qualification for an explicit learning schedule.

The definition is immutable configuration; this module contains only progress.
It keeps the existing runner's decision protocol while allowing each stage to
use a different validation batch size, streak and episode duration.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from numbers import Integral, Real
from typing import Mapping, Sequence

from ..curriculum import CurriculumState, GateDecision


class ScheduleGateView:
    """The active gate plus the complete definition needed to validate history."""
    enabled = True

    def __init__(self, config, stage_index=0):
        stage_index = _integer(stage_index, "stage index")
        self.stages = config.resolved_stages
        self.stage_index = stage_index
        if not 0 <= stage_index < len(self.stages):
            raise ValueError("Stage index is outside learning_schedule.stages")
        self.current = self.stages[stage_index].gate

    def __getattr__(self, name):
        return getattr(self.current, name)

    def scales(self):
        # Kept only for the existing decision/snapshot protocol. Arbitrary
        # stages have no scalar difficulty ordering; their full identity is
        # carried in active_dynamics.
        return (1.0,) * len(self.stages)


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass
class ScheduleState(CurriculumState):
    """A seed-accounted validation ledger with stage-local success requirements."""
    accepted_batches: tuple[dict, ...] = field(default_factory=tuple)
    # Operator-chosen stage changes ({"step", "from_stage", "to_stage"}). Once a
    # stage was chosen by hand, earlier stages need not have passed their gates.
    manual_jumps: tuple[dict, ...] = field(default_factory=tuple)

    def __post_init__(self):
        super().__post_init__()
        # JSON round trips produce lists. Keep the in-memory ledger type and
        # ownership identical to a freshly collected schedule state.
        self.accepted_batches = tuple(dict(item) for item in self.accepted_batches)
        self.manual_jumps = tuple(dict(item) for item in self.manual_jumps)

    def validate(self, config=None):
        super().validate(None)
        if not isinstance(self.accepted_batches, (list, tuple)):
            raise ValueError("accepted_batches must be an array")
        if len(self.accepted_batches) != self.total_checks:
            raise ValueError("Accepted batch ledger must match total_checks")
        if not isinstance(self.manual_jumps, (list, tuple)):
            raise ValueError("manual_jumps must be an array")
        for item in self.manual_jumps:
            if not isinstance(item, Mapping) or set(item) != {"step", "from_stage", "to_stage"}:
                raise ValueError("Each manual stage jump needs step, from_stage and to_stage")
            for key in item:
                _integer(item[key], f"manual jump {key}")
        manual = bool(self.manual_jumps)
        counts = {}
        seed_count = 0
        previous_stage = 0
        for item in self.accepted_batches:
            if not isinstance(item, Mapping) or set(item) != {"stage_index", "episodes"}:
                raise ValueError("Each accepted batch needs stage_index and episodes")
            index = _integer(item["stage_index"], "batch stage")
            episodes = _integer(item["episodes"], "batch episodes", 1)
            if not manual and (index < previous_stage or index > self.stage_index):
                raise ValueError("Accepted batch stages are inconsistent with progress")
            previous_stage = index
            counts[index] = counts.get(index, 0) + 1
            seed_count += episodes
            if config is not None:
                if index >= len(config.stages) or episodes != config.stages[index].gate.validation_episodes:
                    raise ValueError("Accepted batch size differs from its stage gate")
        if seed_count != len(self.used_seeds):
            raise ValueError("Accepted batch ledger must account for every consumed seed")
        if config is None:
            return
        if not 0 <= self.stage_index < len(config.stages):
            raise ValueError("stage_index is outside the configured learning schedule")
        gate = config.stages[self.stage_index].gate
        if self.passed_checks > gate.consecutive_passes:
            raise ValueError("Successful-check streak exceeds this stage's requirement")
        if self.stage_passed != (self.passed_checks == gate.consecutive_passes):
            raise ValueError("Passed-stage flag differs from this stage's streak")
        if self.complete != (self.stage_passed and self.stage_index == len(config.stages) - 1):
            raise ValueError("Complete flag differs from the final qualified stage")
        for index in range(0 if manual else self.stage_index):
            if counts.get(index, 0) < config.stages[index].gate.consecutive_passes:
                raise ValueError("Progress lacks enough validation batches for a previous stage")
        if not manual and counts.get(self.stage_index, 0) < self.passed_checks:
            raise ValueError("Progress lacks enough batches for its successful-check streak")

    def _batch(self, summary, config):
        if not isinstance(summary, Mapping):
            raise ValueError("validation summary must be an object")
        if summary.get("cancelled") or summary.get("interrupted") or summary.get("evaluation_complete") is False:
            raise ValueError("validation was interrupted or incomplete")
        if summary.get("deterministic") is not True:
            raise ValueError("curriculum checks require deterministic policy actions")
        count = _integer(summary.get("episodes"), "validation episodes", 1)
        if count != config.validation_episodes:
            raise ValueError(f"expected {config.validation_episodes} complete episodes, got {count}")
        duration = summary.get("episode_seconds")
        expected = config.stages[self.stage_index].environment.episode_seconds
        if isinstance(duration, bool) or not isinstance(duration, Real) or not math.isclose(duration, expected, rel_tol=0, abs_tol=1e-10):
            raise ValueError("validation duration differs from the resolved stage")
        raw_seeds = summary.get("seeds")
        if isinstance(raw_seeds, (str, bytes)) or not isinstance(raw_seeds, Sequence):
            raise ValueError("validation seeds must be supplied")
        seeds = tuple(_integer(seed, "validation seed") for seed in raw_seeds)
        if len(seeds) != count or len(set(seeds)) != count or set(seeds).intersection(self.used_seeds):
            raise ValueError("Every evaluation needs fresh, distinct, recorded seeds")
        rates = []
        for name in ("final_success_rate", "rail_hit_rate"):
            value = summary.get(name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
            if not math.isclose(value * count, round(value * count), abs_tol=1e-8, rel_tol=0):
                raise ValueError(f"{name} must correspond to a whole number of episodes")
            rates.append(float(value))
        if sum(rates) > 1 + 1e-12:
            raise ValueError("Successful episodes cannot also violate the boundary")
        return seeds, *rates

    def observe(self, summary, step, evaluation_id, config):
        step = _integer(step, "training step")
        if not isinstance(evaluation_id, str) or not evaluation_id:
            raise ValueError("evaluation_id must be a nonempty string")
        self.validate(config)
        if self.complete:
            return self._decision(config, "complete", False, None, "The final stage is already qualified")
        if self.stage_passed:
            return self._decision(config, "advance", False, None, "Current stage is qualified; advance before checking again")
        if evaluation_id in self.used_eval_ids:
            return self._decision(config, "hold", False, None, "Validation ID was already consumed")
        if not self.due(step, config):
            return self._decision(config, "hold", False, None,
                                  f"Next independent check is due at step {self.next_evaluation_step(config)}")
        try:
            seeds, success, boundary = self._batch(summary, config)
        except ValueError as error:
            return self._decision(config, "hold", False, None, f"Ignored validation: {error}")
        passed = success + 1e-12 >= config.final_success_threshold and boundary <= config.rail_hit_threshold + 1e-12
        self.total_checks += 1
        self.last_eval_step, self.last_eval_id = step, evaluation_id
        self.used_eval_ids += (evaluation_id,)
        self.used_seeds += seeds
        self.accepted_batches = tuple(self.accepted_batches) + ({"stage_index": self.stage_index, "episodes": len(seeds)},)
        self.passed_checks = self.passed_checks + 1 if passed else 0
        self.stage_passed = self.passed_checks == config.consecutive_passes
        self.complete = self.stage_passed and self.stage_index == len(config.stages) - 1
        action = "complete" if self.complete else "advance" if self.stage_passed else "hold"
        reason = ("Final configured stage qualified" if self.complete else
                  "Current configured stage qualified" if self.stage_passed else
                  f"Passed {self.passed_checks}/{config.consecutive_passes} independent checks" if passed else
                  f"Keep training in this stage: success {success:.1%}, boundary violations {boundary:.1%}; streak reset")
        self.validate(config)
        return self._decision(config, action, True, passed, reason)

    def advance(self, step, config):
        step = _integer(step, "training step")
        self.validate(config)
        if not self.stage_passed or self.complete:
            raise RuntimeError("A stage can advance only after its nonfinal gate passes")
        if step < max(self.stage_started_step, self.last_eval_step or 0):
            raise ValueError("Stage advancement cannot move the training clock backwards")
        self.stage_index += 1
        self.stage_started_step = step
        self.passed_checks = 0
        self.stage_passed = False
        self.validate(config)
        return 1.0

    def jump(self, step, stage_index, config):
        """Operator choice: continue in ``stage_index`` with a fresh gate streak."""
        step = _integer(step, "training step")
        stage_index = _integer(stage_index, "stage index")
        self.validate(config)
        if not 0 <= stage_index < len(config.stages):
            raise ValueError(f"Stage {stage_index + 1} does not exist; the schedule has {len(config.stages)} stage(s)")
        if step < max(self.stage_started_step, self.last_eval_step or 0):
            raise ValueError("A stage change cannot move the training clock backwards")
        self.manual_jumps = tuple(self.manual_jumps) + (
            {"step": step, "from_stage": self.stage_index, "to_stage": stage_index},)
        self.stage_index = stage_index
        self.stage_started_step = step
        self.passed_checks = 0
        self.stage_passed = False
        self.complete = False
        self.validate(config)

    def to_dict(self):
        self.validate()
        result = asdict(self)
        for name in ("used_eval_ids", "used_seeds", "accepted_batches", "manual_jumps"):
            result[name] = list(result[name])
        if not result["manual_jumps"]:
            result.pop("manual_jumps")  # unchanged progress format without operator jumps
        return {"schema_version": 1, "kind": "learning_schedule", **result}

    @classmethod
    def from_dict(cls, values, config=None):
        if not isinstance(values, Mapping):
            raise ValueError("Schedule progress must be an object")
        values = dict(values)
        kind, version = values.pop("kind", None), values.pop("schema_version", None)
        if kind != "learning_schedule" or isinstance(version, bool) or version != 1:
            raise ValueError("Unsupported learning-schedule progress schema")
        try:
            state = cls(**values)
        except TypeError as error:
            raise ValueError(f"Invalid schedule progress: {error}") from error
        state.validate(config)
        return state


def new_progress(config):
    return ScheduleState() if config.learning_schedule.enabled else CurriculumState()


def restore_progress(values, config):
    cls = ScheduleState if config.learning_schedule.enabled else CurriculumState
    index = values.get("stage_index", 0) if isinstance(values, Mapping) else 0
    return cls.from_dict(values, config.gate_for(index))
