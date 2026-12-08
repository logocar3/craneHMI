"""Pure performance-gated adaptive range controller.

The controller contains no tensors, environment stepping or network state.
It consumes one complete paired evaluation of a frozen actor and changes only
the sampling range that future episode resets will use. A separately tagged
fixed benchmark is supplied for meaningful best-policy comparison, but its
scores never drive this controller's decisions.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, fields
from decimal import Decimal
from fractions import Fraction
import math
from numbers import Integral, Real

from .adaptive_config import AdaptiveCurriculumConfig, AdaptiveParameterSpec, _FrozenMapping, _plain


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


def _bounds(value):
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError("Adaptive bounds must be a mapping")
    result = {}
    for name, pair in value.items():
        try:
            valid = (isinstance(pair, (list, tuple)) and len(pair) == 2 and
                all(not isinstance(v, bool) and isinstance(v, Real) and math.isfinite(v) for v in pair)
                and pair[0] <= pair[1])
        except (ValueError, OverflowError, TypeError):
            valid = False
        if not valid:
            raise ValueError("Adaptive bounds must contain finite ordered pairs")
        result[name] = tuple(pair)
    return result


def _seed_lists(value):
    if not isinstance(value, Mapping) or set(value) != {"distribution", "frontier"}:
        raise ValueError("Paired evaluation needs distribution and frontier seed lists")
    result = {}
    for name, seeds in value.items():
        if not isinstance(seeds, (list, tuple)):
            raise ValueError("Evaluation seeds must be lists")
        result[name] = tuple(_integer(seed, "evaluation seed") for seed in seeds)
        if len(result[name]) != len(set(result[name])):
            raise ValueError("Each evaluation batch needs distinct seeds")
    if set(result["distribution"]) & set(result["frontier"]):
        raise ValueError("Distribution and frontier seed sets must be disjoint")
    return result


@dataclass(frozen=True)
class AdaptiveEvaluationResult:
    policy_checkpoint_id: str
    range_version: int
    config_fingerprint: str
    evaluation_id: str
    bounds: Mapping
    evaluation_transition: int
    evaluation_complete: bool
    deterministic_actor: bool
    distribution_successes: int
    distribution_episodes: int
    frontier_successes: int
    frontier_episodes: int
    distribution_rail_hits: int
    frontier_rail_hits: int
    seeds: Mapping

    def __post_init__(self):
        for name in ("policy_checkpoint_id", "config_fingerprint", "evaluation_id"):
            _text(getattr(self, name), name)
        for name in ("range_version", "evaluation_transition"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        if self.evaluation_complete is not True or self.deterministic_actor is not True:
            raise ValueError("ADR requires complete deterministic actor evaluations")
        for kind in ("distribution", "frontier"):
            episodes = _integer(getattr(self, kind + "_episodes"), kind + " episodes", 1)
            successes = _integer(getattr(self, kind + "_successes"), kind + " successes")
            rail_hits = _integer(getattr(self, kind + "_rail_hits"), kind + " rail hits")
            if successes > episodes or rail_hits > episodes or successes + rail_hits > episodes:
                raise ValueError("Successful episodes and disqualifying boundary hits must be disjoint episode counts")
            for suffix, value in (("episodes", episodes), ("successes", successes), ("rail_hits", rail_hits)):
                object.__setattr__(self, kind + "_" + suffix, value)
        object.__setattr__(self, "bounds", _FrozenMapping(_bounds(self.bounds)))
        seeds = _seed_lists(self.seeds)
        if any(len(seeds[kind]) != getattr(self, kind + "_episodes") for kind in seeds):
            raise ValueError("Evaluation seed lists must account for every requested episode")
        object.__setattr__(self, "seeds", _FrozenMapping(seeds))

    @property
    def metrics(self):
        return {"distribution_success_rate": self.distribution_successes / self.distribution_episodes,
                "frontier_success_rate": self.frontier_successes / self.frontier_episodes,
                "distribution_rail_hit_rate": self.distribution_rail_hits / self.distribution_episodes,
                "frontier_rail_hit_rate": self.frontier_rail_hits / self.frontier_episodes}

    def to_dict(self):
        return {item.name: _plain(getattr(self, item.name)) for item in fields(self)}

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, Mapping):
            raise ValueError("Adaptive evaluation must be an object")
        expected = {item.name for item in fields(cls)}
        if set(value) != expected:
            raise ValueError(f"Adaptive evaluation fields differ: missing={sorted(expected - set(value))}, unknown={sorted(set(value) - expected)}")
        return cls(**dict(value))


@dataclass(frozen=True)
class AdaptiveUpdateDecision:
    action: str
    counted: bool
    changed: bool
    reason: str
    classification: str | None
    parameter: str
    old_range: tuple
    new_range: tuple
    range_version_before: int
    range_version: int
    pass_streak: int
    fail_streak: int
    cooldown_remaining_evaluations: int
    at_target: bool
    target_qualified: bool
    frozen: bool
    evaluation_id: str | None
    policy_checkpoint_id: str | None
    evaluation_transition: int | None
    aggregate_transitions: int
    metrics: Mapping

    def __post_init__(self):
        object.__setattr__(self, "metrics", _FrozenMapping(dict(self.metrics)))

    @property
    def range_version_after(self):
        return self.range_version

    def to_dict(self):
        return {item.name: _plain(getattr(self, item.name)) for item in fields(self)}


def _fraction_compare(count, denominator, threshold):
    # Compare integer event counts with the user-written decimal threshold.
    # This avoids introducing a hidden epsilon near 0.90 or 0.60 boundaries.
    target = Fraction(str(threshold))
    difference = count * target.denominator - denominator * target.numerator
    return (difference > 0) - (difference < 0)


class AdaptiveCurriculumController:
    def __init__(self, config: AdaptiveCurriculumConfig, *, config_fingerprint=None, initial_transition=0):
        if not isinstance(config, AdaptiveCurriculumConfig):
            config = AdaptiveCurriculumConfig.from_dict(config)
        self.config = config
        self.config_fingerprint = _text(config.digest if config_fingerprint is None else config_fingerprint,
                                        "adaptive config fingerprint")
        self.initial_transition = _integer(initial_transition, "initial transition")
        self.lower, self.upper = config.parameter.initial_range
        self.range_version = 0
        self.pass_streak = self.fail_streak = 0
        self.last_change_transition = self.initial_transition
        self.cooldown_remaining_evaluations = 0
        self.next_evaluation_transition = self.initial_transition + config.evaluation.every_transitions
        self.processed_evaluation_ids = []
        self.cancelled_evaluation_ids = []
        self.last_evaluation_transition = -1
        self.last_result = None
        self.last_decision = None
        self.pending_evaluation = None
        self.target_qualified = False
        self.frozen = False
        self.manual_overrides = []

    @property
    def active_parameter(self):
        return self.config.parameter.name

    @property
    def at_target(self):
        return self.upper == self.config.parameter.allowed_range[1]

    @property
    def targets_reached(self):
        return self.target_qualified

    @property
    def should_stop(self):
        return self.target_qualified and not self.config.after_targets_reached.keep_training

    def current_ranges(self):
        return {self.active_parameter: (self.lower, self.upper)}

    def range_snapshot(self):
        return {"schema_version": 1, "range_version": self.range_version,
                "config_fingerprint": self.config_fingerprint,
                "active_parameter": self.active_parameter,
                "bounds": {name: list(pair) for name, pair in self.current_ranges().items()}}

    def current_randomization(self):
        return self.config.parameter.randomization((self.lower, self.upper))

    def due(self, transitions):
        transitions = _integer(transitions, "current transitions")
        return self.config.enabled and self.pending_evaluation is None and transitions >= self.next_evaluation_transition

    def _make_plan(self, policy_checkpoint_id, evaluation_transition, evaluation_id):
        policy_checkpoint_id = _text(policy_checkpoint_id, "policy checkpoint ID")
        evaluation_id = _text(evaluation_id, "evaluation ID")
        evaluation_transition = _integer(evaluation_transition, "evaluation transition")
        if evaluation_transition < self.last_change_transition or evaluation_transition <= self.last_evaluation_transition:
            raise ValueError("Adaptive evaluation needs a newer actor captured after the last range change")
        seeds = self.config.evaluation.seed_sets()
        spec = self.config.parameter
        return {**self.range_snapshot(), "policy_checkpoint_id": policy_checkpoint_id,
                "evaluation_transition": evaluation_transition, "evaluation_id": evaluation_id,
                "deterministic_actor": True,
                "seeds": {key: seeds[key] for key in ("distribution", "frontier")},
                "distribution": {"episodes": self.config.evaluation.distribution_episodes,
                                 "randomization": self.current_randomization()},
                "frontier": {"episodes": self.config.evaluation.frontier_episodes,
                             "randomization": spec.randomization((self.upper, self.upper))},
                "benchmark": {"episodes": self.config.evaluation.benchmark_episodes,
                              "seeds": seeds["benchmark"], "bounds": {spec.name: list(spec.allowed_range)},
                              "randomization": spec.randomization(spec.allowed_range)}}

    def evaluation_plan(self, policy_checkpoint_id, evaluation_transition, evaluation_id):
        """Register one frozen request; repeated identical registration is safe.

        The caller normally consults due(). Explicit final/diagnostic tests may
        request earlier snapshots, which still cannot bypass warmup or streaks.
        """
        plan = self._make_plan(policy_checkpoint_id, evaluation_transition, evaluation_id)
        if evaluation_id in self.processed_evaluation_ids or evaluation_id in self.cancelled_evaluation_ids:
            raise ValueError("Adaptive evaluation IDs cannot be reused")
        if self.pending_evaluation is not None and self.pending_evaluation != plan:
            raise ValueError("One adaptive paired evaluation is already outstanding")
        self.pending_evaluation = deepcopy(plan)
        return deepcopy(plan)

    def cancel_pending_evaluation(self, reason="cancelled"):
        _text(reason, "cancellation reason")
        pending = self.pending_evaluation
        if pending is None:
            return None
        self.cancelled_evaluation_ids.append(pending["evaluation_id"])
        self.pending_evaluation = None
        return {"evaluation_id": pending["evaluation_id"], "reason": reason}

    def _decision(self, *, action, counted, reason, current_transition, result=None, classification=None,
                  old_range=None, old_version=None):
        old_range = (self.lower, self.upper) if old_range is None else old_range
        old_version = self.range_version if old_version is None else old_version
        return AdaptiveUpdateDecision(action, counted, old_version != self.range_version, reason, classification,
            self.active_parameter, tuple(old_range), (self.lower, self.upper), old_version, self.range_version,
            self.pass_streak, self.fail_streak, self.cooldown_remaining_evaluations, self.at_target,
            self.target_qualified, self.frozen, None if result is None else result.evaluation_id,
            None if result is None else result.policy_checkpoint_id,
            None if result is None else result.evaluation_transition, current_transition,
            {} if result is None else result.metrics)

    def _classify(self, result):
        evaluation = self.config.evaluation
        compared = lambda kind, field, limit: _fraction_compare(
            getattr(result, kind + "_" + field), getattr(result, kind + "_episodes"), limit)
        emergency = any(compared(kind, "rail_hits", evaluation.max_rail_hit_rate_emergency) > 0
                        for kind in ("distribution", "frontier"))
        if emergency:
            return "emergency"
        high = all(compared(kind, "successes", evaluation.success_threshold_high) >= 0 and
                   compared(kind, "rail_hits", evaluation.max_rail_hit_rate_to_increase) <= 0
                   for kind in ("distribution", "frontier"))
        if high:
            return "high"
        if any(compared(kind, "successes", evaluation.success_threshold_low) < 0
               for kind in ("distribution", "frontier")):
            return "low"
        return "middle"

    def _move(self, increase, current_transition):
        spec = self.config.parameter
        current = Decimal(str(self.upper))
        delta = Decimal(str(spec.increase_step if increase else spec.decrease_step))
        changed = min(Decimal(str(spec.allowed_range[1])), max(Decimal(str(self.lower)),
                      current + delta if increase else current - delta))
        updated = int(changed) if spec.integer else float(changed)
        self.pass_streak = self.fail_streak = 0
        if updated == self.upper:
            return False
        self.upper = updated
        self.range_version += 1
        self.last_change_transition = current_transition
        self.cooldown_remaining_evaluations = self.config.evaluation.cooldown_evaluations
        self.target_qualified = False
        return True

    def observe(self, result, current_transition):
        current_transition = _integer(current_transition, "current transitions")
        try:
            result = result if isinstance(result, AdaptiveEvaluationResult) else AdaptiveEvaluationResult.from_dict(result)
        except (ValueError, TypeError) as error:
            return self._decision(action="reject_stale", counted=False, reason=f"Invalid paired evaluation: {error}",
                                  current_transition=current_transition)
        reason = None
        if result.evaluation_id in self.processed_evaluation_ids:
            reason = "Duplicate evaluation ID was already consumed"
        elif result.evaluation_id in self.cancelled_evaluation_ids:
            reason = "Evaluation was cancelled or superseded"
        elif result.config_fingerprint != self.config_fingerprint or result.range_version != self.range_version:
            reason = "Evaluation belongs to a different task or range version"
        elif dict(result.bounds) != self.current_ranges():
            reason = "Evaluation range bounds differ from the current snapshot"
        elif result.evaluation_transition < self.last_change_transition:
            reason = "Policy snapshot predates the accepted range change"
        elif result.evaluation_transition > current_transition or result.evaluation_transition <= self.last_evaluation_transition:
            reason = "Evaluation has future or already consumed snapshot steps"
        elif self.pending_evaluation is None:
            reason = "No matching paired evaluation is outstanding"
        else:
            expected = self.pending_evaluation
            for key in ("evaluation_id", "policy_checkpoint_id", "evaluation_transition", "range_version", "config_fingerprint"):
                if getattr(result, key) != expected[key]:
                    reason = f"Paired evaluation identity mismatch: {key}"
                    break
            if reason is None and _plain(result.seeds) != expected["seeds"]:
                reason = "Paired evaluation seeds differ from the frozen request"
            if reason is None and any(getattr(result, kind + "_episodes") != expected[kind]["episodes"]
                                      for kind in ("distribution", "frontier")):
                reason = "Paired evaluation episode count differs from the frozen request"
        if reason is not None:
            return self._decision(action="reject_stale", counted=False, reason=reason,
                                  current_transition=current_transition, result=result)

        old_range, old_version = (self.lower, self.upper), self.range_version
        self.pending_evaluation = None
        self.processed_evaluation_ids.append(result.evaluation_id)
        self.last_evaluation_transition = result.evaluation_transition
        self.next_evaluation_transition = max(self.next_evaluation_transition,
            result.evaluation_transition + self.config.evaluation.every_transitions)
        self.last_result = result.to_dict()
        classification = self._classify(result)
        action = "hold"
        if not self.config.enabled or not self.config.update_ranges or self.frozen:
            self.pass_streak = self.fail_streak = 0
            reason = ("Adaptive updates are disabled" if not self.config.enabled or not self.config.update_ranges else
                      "Target frontier qualified; configured ranges are frozen")
        else:
            cooling = self.cooldown_remaining_evaluations > 0
            fresh = result.evaluation_transition - self.last_change_transition >= self.config.evaluation.min_transitions_after_change
            if cooling or not fresh:
                if cooling:
                    self.cooldown_remaining_evaluations -= 1
                self.pass_streak = self.fail_streak = 0
                reason = "Cooldown / insufficient new transitions at policy capture; evidence recorded without changing bounds"
            elif classification == "high":
                self.pass_streak += 1
                self.fail_streak = 0
                if self.pass_streak < self.config.evaluation.passes_to_increase:
                    reason = "Passing paired evaluation; additional consecutive passes required"
                elif self.at_target:
                    was_qualified = self.target_qualified
                    self.target_qualified = True
                    self.frozen = self.config.after_targets_reached.freeze_ranges
                    self.pass_streak = 0
                    action = "hold" if was_qualified else "target_reached"
                    reason = "Required passing streak qualified the actual maximum frontier"
                else:
                    changed = self._move(True, current_transition)
                    action = "increase" if changed else "hold"
                    reason = ("Required passing streak expanded the next-reset sampling range" if changed else
                              "Configured increment cannot change the representable upper bound")
            elif classification in ("low", "emergency"):
                self.fail_streak += 1
                self.pass_streak = 0
                if not self.config.on_failure.contract_range:
                    self.fail_streak = 0
                    reason = "Failed paired evaluation; contraction disabled by configuration"
                elif classification == "emergency" or self.fail_streak >= self.config.evaluation.failures_to_decrease:
                    changed = self._move(False, current_transition)
                    action = "decrease" if changed else "hold"
                    reason = (("Emergency boundary-hit threshold exceeded" if classification == "emergency" else
                               "Required failing streak") + ("; contracted next-reset sampling range" if changed else
                               "; upper bound is already at its fixed lower floor"))
                else:
                    reason = "Low paired success; additional consecutive failures required"
            else:
                self.pass_streak = self.fail_streak = 0
                reason = "Hysteresis band or expansion safety gate failed; both streaks reset"
        decision = self._decision(action=action, counted=True, reason=reason, current_transition=current_transition,
                                  result=result, classification=classification, old_range=old_range, old_version=old_version)
        self.last_decision = decision.to_dict()
        return decision

    def manual_override(self, ranges, current_transition):
        """Operator-chosen range; validated completely before anything changes.

        The lower bound stays at the initial floor (the controller moves only
        the upper bound). Streaks, cooldown, qualification and freezing reset,
        and the next evaluation waits a full interval for fresh experience.
        """
        current_transition = _integer(current_transition, "current transitions")
        spec = self.config.parameter
        ranges = _bounds(ranges)
        if set(ranges) != {spec.name}:
            raise ValueError(f"Choose a range for {spec.name}")
        lower, upper = ranges[spec.name]
        if lower != spec.initial_range[0]:
            raise ValueError(f"The lower bound of {spec.name} is fixed at {spec.initial_range[0]:g}")
        if not lower <= upper <= spec.allowed_range[1]:
            raise ValueError(f"The upper bound of {spec.name} must lie in [{lower:g}, {spec.allowed_range[1]:g}]")
        if spec.integer:
            if any(int(value) != value for value in (lower, upper)):
                raise ValueError(f"{spec.name} bounds must be whole numbers")
            lower, upper = int(lower), int(upper)
        if current_transition < self.last_change_transition:
            raise ValueError("A manual range change cannot move the training clock backwards")
        if self.pending_evaluation is not None:
            raise ValueError("Cancel the outstanding evaluation before a manual range change")
        record = {"transition": current_transition, "range_version": self.range_version + 1,
                  "previous": [self.lower, self.upper], "ranges": {spec.name: [lower, upper]},
                  "evaluations": len(self.processed_evaluation_ids)}
        self.lower, self.upper = lower, upper
        self.range_version += 1
        self.last_change_transition = current_transition
        self.pass_streak = self.fail_streak = 0
        self.cooldown_remaining_evaluations = 0
        self.target_qualified = self.frozen = False
        self.next_evaluation_transition = max(self.next_evaluation_transition,
                                              current_transition + self.config.evaluation.every_transitions)
        self.manual_overrides.append(record)
        return deepcopy(record)

    def state_dict(self):
        return deepcopy({"schema_version": 1, "mode": "adaptive", "adaptive_config_hash": self.config.digest,
            "config_fingerprint": self.config_fingerprint, "active_parameter": self.active_parameter,
            "initial_transition": self.initial_transition,
            "current_ranges": {name: list(pair) for name, pair in self.current_ranges().items()},
            "range_version": self.range_version, "pass_streak": self.pass_streak, "fail_streak": self.fail_streak,
            "last_change_transition": self.last_change_transition,
            "cooldown_remaining_evaluations": self.cooldown_remaining_evaluations,
            "next_evaluation_transition": self.next_evaluation_transition,
            "processed_evaluation_ids": self.processed_evaluation_ids,
            "cancelled_evaluation_ids": self.cancelled_evaluation_ids,
            "last_evaluation_transition": self.last_evaluation_transition,
            "last_result": self.last_result, "last_decision": self.last_decision,
            "pending_evaluation": self.pending_evaluation,
            "target_qualified": self.target_qualified, "frozen": self.frozen,
            "evaluation_seed_state": {"mode": "fixed_disjoint_blocks", "seeds": self.config.evaluation.seed_sets()},
            "manual_overrides": self.manual_overrides})

    def load_state_dict(self, state):
        """Validate completely before changing a running controller."""
        if isinstance(state, Mapping) and "manual_overrides" not in state:
            state = {**state, "manual_overrides": []}  # checkpoints from before manual control
        if not isinstance(state, Mapping) or set(state) != set(self.state_dict()):
            raise ValueError("Incomplete or unknown adaptive curriculum checkpoint fields")
        manual = state["manual_overrides"]
        if not isinstance(manual, list) or any(not isinstance(item, Mapping) or set(item) != {
                "transition", "range_version", "previous", "ranges", "evaluations"} for item in manual):
            raise ValueError("Invalid manual range-override ledger")
        if (type(state["schema_version"]) is not int or state["schema_version"] != 1 or state["mode"] != "adaptive" or
                state["adaptive_config_hash"] != self.config.digest or
                state["config_fingerprint"] != self.config_fingerprint or state["active_parameter"] != self.active_parameter):
            raise ValueError("Adaptive checkpoint version/configuration/task fingerprint differs")
        initial = _integer(state["initial_transition"], "initial transition")
        fresh = type(self)(self.config, config_fingerprint=self.config_fingerprint, initial_transition=initial)
        for key in ("range_version", "pass_streak", "fail_streak", "last_change_transition",
                    "cooldown_remaining_evaluations", "next_evaluation_transition"):
            setattr(fresh, key, _integer(state[key], key))
        spec, rules = self.config.parameter, self.config.evaluation
        ranges = _bounds(state["current_ranges"])
        if set(ranges) != {self.active_parameter}:
            raise ValueError("Adaptive checkpoint names a different parameter")
        lower, upper = ranges[self.active_parameter]
        if lower != spec.initial_range[0] or not lower <= upper <= spec.allowed_range[1]:
            raise ValueError("Adaptive checkpoint changed its fixed floor or exceeded allowed bounds")
        if spec.integer and any(isinstance(v, bool) or not isinstance(v, Integral) for v in (lower, upper)):
            raise ValueError("Integer adaptive checkpoint contains fractional bounds")
        fresh.lower, fresh.upper = lower, upper
        if fresh.range_version == 0 and (lower, upper) != spec.initial_range:
            raise ValueError("Unchanged range version must retain the initial range")
        # A manual change after the last accepted evaluation means that
        # evaluation's decision no longer describes the current range.
        manual_since = bool(manual) and manual[-1]["evaluations"] == len(state["processed_evaluation_ids"])
        if manual_since and (manual[-1]["range_version"] != fresh.range_version or
                             _bounds(manual[-1]["ranges"]) != {self.active_parameter: (lower, upper)} or
                             manual[-1]["transition"] != fresh.last_change_transition):
            raise ValueError("Manual range override record differs from the saved range")
        if fresh.last_change_transition < initial or fresh.cooldown_remaining_evaluations > rules.cooldown_evaluations:
            raise ValueError("Invalid adaptive change/cooldown checkpoint counters")
        if fresh.next_evaluation_transition < initial + rules.every_transitions:
            raise ValueError("Next adaptive evaluation predates the initial interval")
        if fresh.range_version == 0 and fresh.last_change_transition != initial:
            raise ValueError("Unchanged range version cannot invent a change transition")
        ids, cancelled = state["processed_evaluation_ids"], state["cancelled_evaluation_ids"]
        for values in (ids, cancelled):
            if (not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values)
                    or len(values) != len(set(values))):
                raise ValueError("Invalid adaptive evaluation ID ledger")
        if set(ids) & set(cancelled) or fresh.range_version > len(ids) + len(manual):
            raise ValueError("Adaptive version/ID ledgers are inconsistent")
        if fresh.pass_streak >= rules.passes_to_increase or fresh.fail_streak >= rules.failures_to_decrease:
            raise ValueError("Adaptive checkpoint contains an unconsumed threshold streak")
        if fresh.pass_streak and fresh.fail_streak or max(fresh.pass_streak, fresh.fail_streak) > len(ids):
            raise ValueError("Adaptive streaks contradict accepted evaluation history")
        if fresh.cooldown_remaining_evaluations and (fresh.pass_streak or fresh.fail_streak):
            raise ValueError("Cooldown cannot accumulate adaptive streaks")
        last_step = _integer(state["last_evaluation_transition"], "last evaluation transition", -1)
        if any(not isinstance(state[name], bool) for name in ("target_qualified", "frozen")):
            raise ValueError("Adaptive qualification/frozen flags must be boolean")
        if state["target_qualified"] and (not fresh.at_target or len(ids) < rules.passes_to_increase):
            raise ValueError("Target qualification needs maximum-frontier evaluation evidence")
        if state["frozen"] != (state["target_qualified"] and self.config.after_targets_reached.freeze_ranges):
            raise ValueError("Adaptive frozen flag differs from target qualification/configuration")
        if state["evaluation_seed_state"] != fresh.state_dict()["evaluation_seed_state"]:
            raise ValueError("Adaptive evaluator seed state differs from the fixed seed specification")
        last_result = state["last_result"]
        if ids:
            result = AdaptiveEvaluationResult.from_dict(last_result)
            if (result.evaluation_id != ids[-1] or result.evaluation_transition != last_step or
                    result.config_fingerprint != self.config_fingerprint or (not manual_since and result.range_version not in
                    (fresh.range_version, fresh.range_version - 1))):
                raise ValueError("Adaptive last result contradicts its accepted history")
            if _plain(result.seeds) != {k: self.config.evaluation.seed_sets()[k] for k in ("distribution", "frontier")}:
                raise ValueError("Saved adaptive evaluation seeds differ from configuration")
            if fresh.next_evaluation_transition < last_step + rules.every_transitions:
                raise ValueError("Next adaptive evaluation precedes its configured interval")
        elif (last_result is not None or last_step != -1 or fresh.range_version != len(manual) or fresh.pass_streak
              or fresh.fail_streak or state["last_decision"] is not None or state["target_qualified"]):
            raise ValueError("Adaptive checkpoint invents progress without accepted evaluations")
        decision = state["last_decision"]
        if ids and not manual_since:
            decision_fields = {item.name for item in fields(AdaptiveUpdateDecision)}
            if (not isinstance(decision, Mapping) or set(decision) != decision_fields or
                    decision.get("evaluation_id") != ids[-1] or
                    decision.get("counted") is not True or decision.get("range_version") != fresh.range_version or
                    tuple(decision.get("new_range", ())) != (fresh.lower, fresh.upper) or
                    decision.get("pass_streak") != fresh.pass_streak or decision.get("fail_streak") != fresh.fail_streak or
                    decision.get("cooldown_remaining_evaluations") != fresh.cooldown_remaining_evaluations or
                    decision.get("target_qualified") != state["target_qualified"] or decision.get("frozen") != state["frozen"]):
                raise ValueError("Adaptive decision record contradicts saved state")
            for key in ("range_version_before", "range_version", "pass_streak", "fail_streak",
                        "cooldown_remaining_evaluations", "evaluation_transition", "aggregate_transitions"):
                _integer(decision[key], f"adaptive decision {key}")
            for key in ("counted", "changed", "at_target", "target_qualified", "frozen"):
                if not isinstance(decision[key], bool):
                    raise ValueError("Adaptive decision flags must be boolean")
            changed = result.range_version != fresh.range_version
            if (decision["policy_checkpoint_id"] != result.policy_checkpoint_id or
                    decision["evaluation_transition"] != result.evaluation_transition or
                    decision["parameter"] != self.active_parameter or
                    decision["range_version_before"] != result.range_version or
                    decision["changed"] != changed or decision["at_target"] != fresh.at_target or
                    decision["metrics"] != result.metrics or
                    decision["classification"] != fresh._classify(result) or
                    _bounds({self.active_parameter: decision["old_range"]}) != dict(result.bounds)):
                raise ValueError("Adaptive decision identity/metrics differ from its paired evaluation")
            arrival = decision["aggregate_transitions"]
            if arrival < max(result.evaluation_transition, fresh.last_change_transition):
                raise ValueError("Adaptive decision arrival predates its policy or last range change")
            if changed:
                if decision["action"] not in ("increase", "decrease") or fresh.last_change_transition != arrival:
                    raise ValueError("Adaptive range change needs a matching update action/transition")
                old_lower, old_upper = result.bounds[self.active_parameter]
                delta = Decimal(str(spec.increase_step if decision["action"] == "increase" else -spec.decrease_step))
                expected_upper = min(Decimal(str(spec.allowed_range[1])),
                    max(Decimal(str(old_lower)), Decimal(str(old_upper)) + delta))
                restored_upper = int(expected_upper) if spec.integer else float(expected_upper)
                if old_lower != fresh.lower or restored_upper != fresh.upper:
                    raise ValueError("Adaptive range change differs from the configured increment")
            elif decision["action"] not in ("hold", "target_reached") or dict(result.bounds) != fresh.current_ranges():
                raise ValueError("Adaptive hold/qualification cannot change its range")
        fresh.processed_evaluation_ids = list(ids)
        fresh.cancelled_evaluation_ids = list(cancelled)
        fresh.last_evaluation_transition = last_step
        fresh.last_result = deepcopy(last_result)
        fresh.last_decision = deepcopy(decision)
        fresh.target_qualified = state["target_qualified"]
        fresh.frozen = state["frozen"]
        fresh.manual_overrides = deepcopy(list(manual))
        pending = state["pending_evaluation"]
        if pending is not None:
            if not isinstance(pending, Mapping):
                raise ValueError("Pending adaptive evaluation must be an object")
            expected = fresh._make_plan(pending.get("policy_checkpoint_id"), pending.get("evaluation_transition"),
                                        pending.get("evaluation_id"))
            if pending != expected or pending["evaluation_id"] in set(ids) | set(cancelled):
                raise ValueError("Pending adaptive evaluation differs from its frozen plan")
            fresh.pending_evaluation = deepcopy(pending)
        self.__dict__.update(fresh.__dict__)

    def status(self, transitions=None):
        value = self.state_dict()
        spec = self.config.parameter
        rules = self.config.evaluation
        value.update(parameter_specs={spec.name: spec.to_dict()},
                     at_target=self.at_target, targets_reached=self.target_qualified,
                     should_stop=self.should_stop, allowed_range=list(spec.allowed_range),
                     increase_step=spec.increase_step, decrease_step=spec.decrease_step,
                     next_increase=min(spec.allowed_range[1], float(Decimal(str(self.upper)) + Decimal(str(spec.increase_step)))),
                     next_decrease=max(self.lower, float(Decimal(str(self.upper)) - Decimal(str(spec.decrease_step)))),
                     updates_enabled=self.config.enabled and self.config.update_ranges,
                     required_passes=rules.passes_to_increase, required_failures=rules.failures_to_decrease,
                     min_transitions_after_change=rules.min_transitions_after_change,
                     cooldown_evaluations=rules.cooldown_evaluations,
                     success_threshold_high=rules.success_threshold_high,
                     success_threshold_low=rules.success_threshold_low,
                     max_rail_hit_rate_to_increase=rules.max_rail_hit_rate_to_increase,
                     max_rail_hit_rate_emergency=rules.max_rail_hit_rate_emergency,
                     last_metrics=None if self.last_result is None else AdaptiveEvaluationResult.from_dict(self.last_result).metrics)
        if transitions is not None:
            value["transitions_since_change"] = max(0, _integer(transitions, "current transitions") - self.last_change_transition)
            value["evaluation_due"] = self.due(transitions)
        return value


__all__ = ["AdaptiveParameterSpec", "AdaptiveCurriculumConfig", "AdaptiveEvaluationResult",
           "AdaptiveUpdateDecision", "AdaptiveCurriculumController"]
