"""Sequential adaptive phases: one held or adapted condition at a time.

A phased schedule (``adaptive.phases``) runs its phases in order. Every
adaptive parameter is randomized from the start at its initial range; only the
active phase's parameter moves. A phase without a parameter holds the current
condition until the paired evaluation passes ``passes_to_increase`` times. A
parameter phase ends when its target range qualifies the same way. Then the
next phase starts (its reward, if any, replaces the training reward) and the
finished parameter keeps its final range. The last phase's qualification is
the schedule's target qualification.

Evaluation and decision rules are those of the single-parameter controller:
the same paired distribution/frontier tests, hysteresis, streaks, cooldown,
fresh-transition requirement and emergency contraction. Parameters with
``movable_boundary: both`` widen symmetrically around their initial interval;
their frontier is tested at the upper edge while the distribution test covers
the whole current range.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, fields
from decimal import Decimal
from numbers import Integral

from .adaptive_config import AdaptiveCurriculumConfig, _plain
from .adaptive_curriculum import (AdaptiveEvaluationResult, AdaptiveUpdateDecision, _bounds,
                                  _fraction_compare, _integer, _text)


@dataclass(frozen=True)
class PhasedUpdateDecision(AdaptiveUpdateDecision):
    phase_index: int = 0
    phase_name: str = ""
    phase_changed: bool = False


def _number(value, spec):
    return int(value) if spec.integer else float(value)


class PhasedAdaptiveController:
    """Controller for ``adaptive.phases``; same interface as the single-parameter controller."""

    def __init__(self, config: AdaptiveCurriculumConfig, *, config_fingerprint=None, initial_transition=0):
        if not isinstance(config, AdaptiveCurriculumConfig):
            config = AdaptiveCurriculumConfig.from_dict(config)
        if not config.phased:
            raise ValueError("PhasedAdaptiveController requires adaptive.phases")
        self.config = config
        self.config_fingerprint = _text(config.digest if config_fingerprint is None else config_fingerprint,
                                        "adaptive config fingerprint")
        self.initial_transition = _integer(initial_transition, "initial transition")
        self.phase_index = 0
        self.ranges = {name: tuple(spec.initial_range) for name, spec in config.parameters.items()}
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

    # -- identity -------------------------------------------------------
    @property
    def phase(self):
        return self.config.phases[self.phase_index]

    @property
    def active_parameter(self):
        return self.phase.parameter

    @property
    def active_spec(self):
        name = self.active_parameter
        return None if name is None else self.config.parameters[name]

    @property
    def lower(self):
        return None if self.active_parameter is None else self.ranges[self.active_parameter][0]

    @property
    def upper(self):
        return None if self.active_parameter is None else self.ranges[self.active_parameter][1]

    @property
    def last_phase(self):
        return self.phase_index == len(self.config.phases) - 1

    @property
    def at_target(self):
        spec = self.active_spec
        if spec is None:
            return True
        lower, upper = self.ranges[spec.name]
        return upper == spec.allowed_range[1] and (not spec.both or lower == spec.allowed_range[0])

    @property
    def targets_reached(self):
        return self.target_qualified

    @property
    def should_stop(self):
        return self.target_qualified and not self.config.after_targets_reached.keep_training

    def current_ranges(self):
        return dict(self.ranges)

    def range_snapshot(self):
        return {"schema_version": 2, "range_version": self.range_version,
                "config_fingerprint": self.config_fingerprint,
                "phase_index": self.phase_index, "phase_name": self.phase.name,
                "active_parameter": self.active_parameter,
                "bounds": {name: list(pair) for name, pair in self.ranges.items()}}

    def current_randomization(self):
        return self.config.randomization(self.ranges)

    def phase_reward(self, index=None):
        """Reward expression introduced by phase ``index`` itself (None: unchanged)."""
        phase = self.config.phases[self.phase_index if index is None else index]
        return None if phase.reward is None else phase.reward["expression"]

    def restore_range(self, snapshot):
        """Adopt a saved range snapshot (evaluator-side plan reconstruction)."""
        self.phase_index = _integer(snapshot["phase_index"], "phase index")
        if self.phase_index >= len(self.config.phases):
            raise ValueError("Adaptive range snapshot phase is outside adaptive.phases")
        self.ranges = {name: tuple(pair) for name, pair in _bounds(snapshot["bounds"]).items()}
        self.range_version = _integer(snapshot["range_version"], "range version")

    def due(self, transitions):
        transitions = _integer(transitions, "current transitions")
        return self.config.enabled and self.pending_evaluation is None and transitions >= self.next_evaluation_transition

    # -- evaluation plans ----------------------------------------------
    def _frontier_ranges(self):
        spec = self.active_spec
        ranges = dict(self.ranges)
        if spec is not None:
            upper = ranges[spec.name][1]
            ranges[spec.name] = (upper, upper)
        return ranges

    def _make_plan(self, policy_checkpoint_id, evaluation_transition, evaluation_id):
        policy_checkpoint_id = _text(policy_checkpoint_id, "policy checkpoint ID")
        evaluation_id = _text(evaluation_id, "evaluation ID")
        evaluation_transition = _integer(evaluation_transition, "evaluation transition")
        if evaluation_transition < self.last_change_transition or evaluation_transition <= self.last_evaluation_transition:
            raise ValueError("Adaptive evaluation needs a newer actor captured after the last range change")
        seeds = self.config.evaluation.seed_sets()
        rules = self.config.evaluation
        return {**self.range_snapshot(), "policy_checkpoint_id": policy_checkpoint_id,
                "evaluation_transition": evaluation_transition, "evaluation_id": evaluation_id,
                "deterministic_actor": True,
                "seeds": {key: seeds[key] for key in ("distribution", "frontier")},
                "distribution": {"episodes": rules.distribution_episodes,
                                 "randomization": self.current_randomization()},
                "frontier": {"episodes": rules.frontier_episodes,
                             "randomization": self.config.randomization(self._frontier_ranges())},
                "benchmark": {"episodes": rules.benchmark_episodes, "seeds": seeds["benchmark"],
                              "bounds": {name: list(spec.allowed_range) for name, spec in self.config.parameters.items()},
                              "randomization": self.config.allowed_randomization()}}

    def evaluation_plan(self, policy_checkpoint_id, evaluation_transition, evaluation_id):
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

    # -- decisions ------------------------------------------------------
    def _active_pair(self):
        return (None, None) if self.active_parameter is None else self.ranges[self.active_parameter]

    def _decision(self, *, action, counted, reason, current_transition, result=None, classification=None,
                  old_range=None, old_version=None, old_phase=None, parameter=None):
        old_range = self._active_pair() if old_range is None else old_range
        old_version = self.range_version if old_version is None else old_version
        old_phase = self.phase_index if old_phase is None else old_phase
        name = self.active_parameter if parameter is None else parameter
        new_range = (None, None) if name is None else self.ranges[name]
        return PhasedUpdateDecision(action, counted, old_version != self.range_version, reason, classification,
            name or "", tuple(old_range), tuple(new_range), old_version, self.range_version,
            self.pass_streak, self.fail_streak, self.cooldown_remaining_evaluations, self.at_target,
            self.target_qualified, self.frozen, None if result is None else result.evaluation_id,
            None if result is None else result.policy_checkpoint_id,
            None if result is None else result.evaluation_transition, current_transition,
            {} if result is None else result.metrics,
            phase_index=self.phase_index, phase_name=self.phase.name, phase_changed=old_phase != self.phase_index)

    def _classify(self, result):
        evaluation = self.config.evaluation
        compared = lambda kind, field, limit: _fraction_compare(
            getattr(result, kind + "_" + field), getattr(result, kind + "_episodes"), limit)
        if any(compared(kind, "rail_hits", evaluation.max_rail_hit_rate_emergency) > 0
               for kind in ("distribution", "frontier")):
            return "emergency"
        if all(compared(kind, "successes", evaluation.success_threshold_high) >= 0 and
               compared(kind, "rail_hits", evaluation.max_rail_hit_rate_to_increase) <= 0
               for kind in ("distribution", "frontier")):
            return "high"
        if any(compared(kind, "successes", evaluation.success_threshold_low) < 0
               for kind in ("distribution", "frontier")):
            return "low"
        return "middle"

    def _changed(self, current_transition):
        self.range_version += 1
        self.last_change_transition = current_transition
        self.cooldown_remaining_evaluations = self.config.evaluation.cooldown_evaluations

    def _move(self, increase, current_transition):
        spec = self.active_spec
        lower, upper = (Decimal(str(value)) for value in self.ranges[spec.name])
        allowed_low, allowed_high = (Decimal(str(value)) for value in spec.allowed_range)
        initial_low, initial_high = (Decimal(str(value)) for value in spec.initial_range)
        step = Decimal(str(spec.increase_step if increase else spec.decrease_step))
        if increase:
            new_upper = min(allowed_high, upper + step)
            new_lower = max(allowed_low, lower - step) if spec.both else lower
        elif spec.both:
            new_upper = max(initial_high, upper - step)
            new_lower = min(initial_low, lower + step)
        else:
            new_upper = max(lower, upper - step)
            new_lower = lower
        updated = (_number(new_lower, spec), _number(new_upper, spec))
        self.pass_streak = self.fail_streak = 0
        if updated == self.ranges[spec.name]:
            return False
        self.ranges[spec.name] = updated
        self._changed(current_transition)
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

        old_range, old_version, old_phase = self._active_pair(), self.range_version, self.phase_index
        old_parameter = self.active_parameter
        self.pending_evaluation = None
        self.processed_evaluation_ids.append(result.evaluation_id)
        self.last_evaluation_transition = result.evaluation_transition
        self.next_evaluation_transition = max(self.next_evaluation_transition,
            result.evaluation_transition + self.config.evaluation.every_transitions)
        self.last_result = result.to_dict()
        classification = self._classify(result)
        action = "hold"
        rules = self.config.evaluation
        if not self.config.enabled or not self.config.update_ranges or self.frozen:
            self.pass_streak = self.fail_streak = 0
            reason = ("Adaptive updates are disabled" if not self.config.enabled or not self.config.update_ranges else
                      "Target frontier qualified; configured ranges are frozen")
        else:
            cooling = self.cooldown_remaining_evaluations > 0
            fresh = result.evaluation_transition - self.last_change_transition >= rules.min_transitions_after_change
            if cooling or not fresh:
                if cooling:
                    self.cooldown_remaining_evaluations -= 1
                self.pass_streak = self.fail_streak = 0
                reason = "Cooldown / insufficient new transitions at policy capture; evidence recorded without changing bounds"
            elif classification == "high":
                self.pass_streak += 1
                self.fail_streak = 0
                if self.pass_streak < rules.passes_to_increase:
                    reason = "Passing paired evaluation; additional consecutive passes required"
                elif self.at_target and not self.last_phase:
                    finished = self.phase.name
                    self.phase_index += 1
                    self.pass_streak = 0
                    self._changed(current_transition)
                    action = "phase_advance"
                    reason = f"Phase {finished} qualified; starting phase {self.phase.name}"
                elif self.at_target:
                    was_qualified = self.target_qualified
                    self.target_qualified = True
                    self.frozen = self.config.after_targets_reached.freeze_ranges
                    self.pass_streak = 0
                    action = "hold" if was_qualified else "target_reached"
                    reason = "Required passing streak qualified the final phase"
                else:
                    changed = self._move(True, current_transition)
                    action = "increase" if changed else "hold"
                    reason = ("Required passing streak expanded the next-reset sampling range" if changed else
                              "Configured increment cannot change the representable range")
            elif classification in ("low", "emergency"):
                self.fail_streak += 1
                self.pass_streak = 0
                if self.active_spec is None:
                    self.fail_streak = 0
                    reason = "Failed paired evaluation; a held phase has no range to contract"
                elif not self.config.on_failure.contract_range:
                    self.fail_streak = 0
                    reason = "Failed paired evaluation; contraction disabled by configuration"
                elif classification == "emergency" or self.fail_streak >= rules.failures_to_decrease:
                    changed = self._move(False, current_transition)
                    action = "decrease" if changed else "hold"
                    reason = (("Emergency boundary-hit threshold exceeded" if classification == "emergency" else
                               "Required failing streak") + ("; contracted next-reset sampling range" if changed else
                               "; range is already at its initial interval"))
                else:
                    reason = "Low paired success; additional consecutive failures required"
            else:
                self.pass_streak = self.fail_streak = 0
                reason = "Hysteresis band or expansion safety gate failed; both streaks reset"
        decision = self._decision(action=action, counted=True, reason=reason, current_transition=current_transition,
                                  result=result, classification=classification, old_range=old_range,
                                  old_version=old_version, old_phase=old_phase,
                                  parameter=old_parameter if action != "phase_advance" else None)
        self.last_decision = decision.to_dict()
        return decision

    # -- operator control -----------------------------------------------
    def _checked_ranges(self, ranges):
        checked = dict(self.ranges)
        for name, pair in _bounds(ranges).items():
            spec = self.config.parameters.get(name)
            if spec is None:
                raise ValueError(f"{name} is not an adaptive parameter of this schedule")
            lower, upper = pair
            if not spec.allowed_range[0] <= lower <= upper <= spec.allowed_range[1]:
                raise ValueError(f"{name} must lie inside its allowed range {list(spec.allowed_range)}")
            if spec.both:
                if lower > spec.initial_range[0] or upper < spec.initial_range[1]:
                    raise ValueError(f"{name} widens around its initial range {list(spec.initial_range)}; "
                                     "choose bounds that contain it")
            elif lower != spec.initial_range[0]:
                raise ValueError(f"The lower bound of {name} is fixed at {spec.initial_range[0]:g}")
            if spec.integer:
                if any(int(value) != value for value in pair):
                    raise ValueError(f"{name} bounds must be whole numbers")
                lower, upper = int(lower), int(upper)
            checked[name] = (lower, upper)
        return checked

    def manual_override(self, ranges=None, current_transition=0, *, phase_index=None):
        """Operator-chosen phase and/or ranges; validated before anything changes.

        Streaks, cooldown, qualification and freezing reset, and the next
        evaluation waits a full interval for fresh experience. The caller
        installs the chosen phase's reward.
        """
        current_transition = _integer(current_transition, "current transitions")
        phase = self.phase_index if phase_index is None else _integer(phase_index, "phase index")
        if phase >= len(self.config.phases):
            raise ValueError(f"Phase {phase + 1} does not exist; the schedule has {len(self.config.phases)} phases")
        checked = self._checked_ranges(ranges or {})
        if phase == self.phase_index and checked == self.ranges:
            raise ValueError("The chosen phase and ranges are already active")
        if current_transition < self.last_change_transition:
            raise ValueError("A manual schedule change cannot move the training clock backwards")
        if self.pending_evaluation is not None:
            raise ValueError("Cancel the outstanding evaluation before a manual schedule change")
        record = {"transition": current_transition, "range_version": self.range_version + 1,
                  "previous_phase": self.phase_index, "phase_index": phase,
                  "ranges": {name: list(pair) for name, pair in checked.items()},
                  "evaluations": len(self.processed_evaluation_ids)}
        self.phase_index, self.ranges = phase, checked
        self.range_version += 1
        self.last_change_transition = current_transition
        self.pass_streak = self.fail_streak = 0
        self.cooldown_remaining_evaluations = 0
        self.target_qualified = self.frozen = False
        self.next_evaluation_transition = max(self.next_evaluation_transition,
                                              current_transition + self.config.evaluation.every_transitions)
        self.manual_overrides.append(record)
        return deepcopy(record)

    # -- checkpoints ----------------------------------------------------
    def state_dict(self):
        return deepcopy({"schema_version": 2, "mode": "adaptive_phases", "adaptive_config_hash": self.config.digest,
            "config_fingerprint": self.config_fingerprint, "initial_transition": self.initial_transition,
            "phase_index": self.phase_index,
            "current_ranges": {name: list(pair) for name, pair in self.ranges.items()},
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
        if isinstance(state, dict) and "manual_overrides" not in state:
            state = {**state, "manual_overrides": []}
        if not isinstance(state, dict) or set(state) != set(self.state_dict()):
            raise ValueError("Incomplete or unknown adaptive phase checkpoint fields")
        manual = state["manual_overrides"]
        if not isinstance(manual, list) or any(not isinstance(item, dict) or set(item) != {
                "transition", "range_version", "previous_phase", "phase_index", "ranges", "evaluations"}
                for item in manual):
            raise ValueError("Invalid manual schedule-override ledger")
        if (type(state["schema_version"]) is not int or state["schema_version"] != 2 or
                state["mode"] != "adaptive_phases" or state["adaptive_config_hash"] != self.config.digest or
                state["config_fingerprint"] != self.config_fingerprint):
            raise ValueError("Adaptive phase checkpoint version/configuration/task fingerprint differs")
        rules = self.config.evaluation
        fresh = type(self)(self.config, config_fingerprint=self.config_fingerprint,
                           initial_transition=_integer(state["initial_transition"], "initial transition"))
        fresh.phase_index = _integer(state["phase_index"], "phase index")
        if fresh.phase_index >= len(self.config.phases):
            raise ValueError("Adaptive checkpoint phase is outside adaptive.phases")
        for key in ("range_version", "pass_streak", "fail_streak", "last_change_transition",
                    "cooldown_remaining_evaluations", "next_evaluation_transition"):
            setattr(fresh, key, _integer(state[key], key))
        ranges = _bounds(state["current_ranges"])
        if set(ranges) != set(self.config.parameters):
            raise ValueError("Adaptive checkpoint names different parameters")
        later = {phase.parameter for phase in self.config.phases[fresh.phase_index + 1:] if phase.parameter}
        for name, spec in self.config.parameters.items():
            lower, upper = ranges[name]
            if not spec.allowed_range[0] <= lower <= upper <= spec.allowed_range[1]:
                raise ValueError(f"Adaptive checkpoint range for {name} exceeds its allowed bounds")
            if spec.both:
                if lower > spec.initial_range[0] or upper < spec.initial_range[1]:
                    raise ValueError(f"Adaptive checkpoint range for {name} no longer contains its initial range")
            elif lower != spec.initial_range[0]:
                raise ValueError(f"Adaptive checkpoint changed the fixed floor of {name}")
            if spec.integer and any(isinstance(v, bool) or not isinstance(v, Integral) for v in (lower, upper)):
                raise ValueError("Integer adaptive checkpoint contains fractional bounds")
            if name in later and (lower, upper) != spec.initial_range and not manual:
                raise ValueError(f"Parameter {name} of a later phase changed before its phase started")
        fresh.ranges = {name: tuple(pair) for name, pair in ranges.items()}
        if fresh.range_version == 0 and (fresh.phase_index or fresh.ranges != {
                name: tuple(spec.initial_range) for name, spec in self.config.parameters.items()}):
            raise ValueError("Unchanged range version must retain the first phase and initial ranges")
        manual_since = bool(manual) and manual[-1]["evaluations"] == len(state["processed_evaluation_ids"])
        if manual_since and (manual[-1]["range_version"] != fresh.range_version or
                             manual[-1]["phase_index"] != fresh.phase_index or
                             _bounds(manual[-1]["ranges"]) != fresh.ranges or
                             manual[-1]["transition"] != fresh.last_change_transition):
            raise ValueError("Manual schedule override record differs from the saved state")
        if fresh.last_change_transition < fresh.initial_transition or fresh.cooldown_remaining_evaluations > rules.cooldown_evaluations:
            raise ValueError("Invalid adaptive change/cooldown checkpoint counters")
        if fresh.next_evaluation_transition < fresh.initial_transition + rules.every_transitions:
            raise ValueError("Next adaptive evaluation predates the initial interval")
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
        if any(not isinstance(state[name], bool) for name in ("target_qualified", "frozen")):
            raise ValueError("Adaptive qualification/frozen flags must be boolean")
        if state["target_qualified"] and (not fresh.last_phase or not fresh.at_target or len(ids) < rules.passes_to_increase):
            raise ValueError("Target qualification needs the final phase's qualifying evidence")
        if state["frozen"] != (state["target_qualified"] and self.config.after_targets_reached.freeze_ranges):
            raise ValueError("Adaptive frozen flag differs from target qualification/configuration")
        if state["evaluation_seed_state"] != fresh.state_dict()["evaluation_seed_state"]:
            raise ValueError("Adaptive evaluator seed state differs from the fixed seed specification")
        last_step = _integer(state["last_evaluation_transition"], "last evaluation transition", -1)
        last_result, decision = state["last_result"], state["last_decision"]
        if ids:
            result = AdaptiveEvaluationResult.from_dict(last_result)
            if (result.evaluation_id != ids[-1] or result.evaluation_transition != last_step or
                    result.config_fingerprint != self.config_fingerprint or
                    (not manual_since and result.range_version not in (fresh.range_version, fresh.range_version - 1))):
                raise ValueError("Adaptive last result contradicts its accepted history")
            if fresh.next_evaluation_transition < last_step + rules.every_transitions:
                raise ValueError("Next adaptive evaluation precedes its configured interval")
            expected_fields = {item.name for item in fields(PhasedUpdateDecision)}
            if (not isinstance(decision, dict) or set(decision) != expected_fields or
                    decision.get("evaluation_id") != ids[-1] or decision.get("counted") is not True):
                raise ValueError("Adaptive decision record contradicts saved state")
            if not manual_since and (
                    decision.get("range_version") != fresh.range_version or
                    decision.get("phase_index") != fresh.phase_index or
                    decision.get("pass_streak") != fresh.pass_streak or decision.get("fail_streak") != fresh.fail_streak or
                    decision.get("target_qualified") != state["target_qualified"] or decision.get("frozen") != state["frozen"]):
                raise ValueError("Adaptive decision record contradicts saved state")
        elif (last_result is not None or last_step != -1 or fresh.range_version != len(manual) or fresh.pass_streak or
              fresh.fail_streak or decision is not None or state["target_qualified"]):
            raise ValueError("Adaptive checkpoint invents progress without accepted evaluations")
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
            if not isinstance(pending, dict):
                raise ValueError("Pending adaptive evaluation must be an object")
            expected = fresh._make_plan(pending.get("policy_checkpoint_id"), pending.get("evaluation_transition"),
                                        pending.get("evaluation_id"))
            if pending != expected or pending["evaluation_id"] in set(ids) | set(cancelled):
                raise ValueError("Pending adaptive evaluation differs from its frozen plan")
            fresh.pending_evaluation = deepcopy(pending)
        self.__dict__.update(fresh.__dict__)

    def status(self, transitions=None):
        value = self.state_dict()
        spec, rules = self.active_spec, self.config.evaluation
        value.update(
            active_parameter=self.active_parameter, phase_name=self.phase.name,
            phase_count=len(self.config.phases), phases=[phase.to_dict() for phase in self.config.phases],
            parameter_specs={name: item.to_dict() for name, item in self.config.parameters.items()},
            at_target=self.at_target, targets_reached=self.target_qualified, should_stop=self.should_stop,
            allowed_range=None if spec is None else list(spec.allowed_range),
            movable_boundary=None if spec is None else spec.movable_boundary,
            increase_step=None if spec is None else spec.increase_step,
            decrease_step=None if spec is None else spec.decrease_step,
            updates_enabled=self.config.enabled and self.config.update_ranges,
            required_passes=rules.passes_to_increase, required_failures=rules.failures_to_decrease,
            min_transitions_after_change=rules.min_transitions_after_change,
            cooldown_evaluations=rules.cooldown_evaluations,
            success_threshold_high=rules.success_threshold_high, success_threshold_low=rules.success_threshold_low,
            max_rail_hit_rate_to_increase=rules.max_rail_hit_rate_to_increase,
            max_rail_hit_rate_emergency=rules.max_rail_hit_rate_emergency,
            last_metrics=None if self.last_result is None else AdaptiveEvaluationResult.from_dict(self.last_result).metrics)
        if transitions is not None:
            value["transitions_since_change"] = max(0, _integer(transitions, "current transitions") - self.last_change_transition)
            value["evaluation_due"] = self.due(transitions)
        return value


def create_adaptive_controller(config, *, config_fingerprint=None, initial_transition=0):
    """The controller matching an adaptive configuration (phased or single-parameter)."""
    from .adaptive_curriculum import AdaptiveCurriculumController
    if not isinstance(config, AdaptiveCurriculumConfig):
        config = AdaptiveCurriculumConfig.from_dict(config)
    cls = PhasedAdaptiveController if config.phased else AdaptiveCurriculumController
    return cls(config, config_fingerprint=config_fingerprint, initial_transition=initial_transition)


def controller_for_range(config, snapshot):
    """A controller positioned at a saved range snapshot, for plan reconstruction."""
    controller = create_adaptive_controller(config, config_fingerprint=snapshot["config_fingerprint"])
    if isinstance(controller, PhasedAdaptiveController):
        controller.restore_range(snapshot)
    else:
        controller.lower, controller.upper = snapshot["bounds"][controller.active_parameter]
        controller.range_version = snapshot["range_version"]
    return controller


__all__ = ["PhasedAdaptiveController", "PhasedUpdateDecision", "create_adaptive_controller", "controller_for_range"]
